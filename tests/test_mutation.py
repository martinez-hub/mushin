# Copyright 2023, MASSACHUSETTS INSTITUTE OF TECHNOLOGY
# SPDX-License-Identifier: MIT
"""The weekly mutation run (.github/workflows/mutation.yml and
scripts/mutation.py).

Each check here is a way the run could go on reporting while it tested less
than it says, or report what it should not: a leg naming a test file that was
renamed (mutmut then runs fewer tests and finds more survivors), mutants
judged by xdist workers that never load them, last week's mutated copies
tested in place of this week's code, a survivor reported again each week
because its mutant was renumbered, or a run on a pull request filing issues.
"""

from __future__ import annotations

import ast
import configparser
import importlib.util
import json
import re
import sys
from collections import Counter
from functools import cache
from pathlib import Path

import pytest
import yaml
from hypothesis import settings

ROOT = Path(__file__).resolve().parents[1]


@cache
def _script():
    spec = importlib.util.spec_from_file_location(
        "mushin_mutation_script", ROOT / "scripts" / "mutation.py"
    )
    module = importlib.util.module_from_spec(spec)
    # A dataclass reads its module from sys.modules while it is defined.
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@cache
def _workflow() -> dict:
    text = (ROOT / ".github" / "workflows" / "mutation.yml").read_text("utf-8")
    return yaml.safe_load(text)


def _mutmut_list(text: str) -> list[str]:
    """A list value as mutmut reads it from setup.cfg (its `setup_cfg_conf`):
    one item per line when there are several."""
    return [line for line in text.split("\n") if line] if "\n" in text else [text]


@pytest.mark.parametrize("name", sorted(_script().LEGS))
def test_every_leg_names_files_that_exist(name):
    leg = _script().LEGS[name]
    assert leg.mutate and leg.tests
    for path in leg.mutate:
        assert re.fullmatch(r"src/mushin/[\w/]+\.py", path), path
        assert (ROOT / path).is_file(), path
    for path in leg.tests:
        assert re.fullmatch(r"tests/test_\w+\.py", path), path
        assert (ROOT / path).is_file(), path


@pytest.mark.parametrize("name", sorted(_script().LEGS))
def test_a_leg_leaves_out_only_tests_it_runs(name):
    """A deselected test that was renamed or moved would run again, and
    fail the leg's stats run; one from a file the leg does not run is a
    mistake for another leg's list."""
    leg = _script().LEGS[name]
    assert len(set(leg.deselect)) == len(leg.deselect)
    for node in leg.deselect:
        path, _, test = node.partition("::")
        assert path in leg.tests, node
        tree = ast.parse((ROOT / path).read_text("utf-8"))
        defined = {
            n.name
            for n in tree.body
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
        }
        assert test in defined, node


def test_no_module_is_mutated_by_two_legs():
    mutated = Counter(p for leg in _script().LEGS.values() for p in leg.mutate)
    assert [p for p, n in mutated.items() if n > 1] == []


@pytest.mark.parametrize("name", sorted(_script().LEGS))
def test_a_legs_configuration_is_what_mutmut_reads(name):
    parser = configparser.ConfigParser()
    parser.read_string(_script().config_text(name))
    section = parser["mutmut"]
    leg = _script().LEGS[name]
    assert _mutmut_list(section["only_mutate"]) == list(leg.mutate)
    assert _mutmut_list(section["pytest_add_cli_args_test_selection"]) == list(
        leg.tests
    )
    assert _mutmut_list(section["pytest_add_cli_args"]) == [
        *_script().PYTEST_ARGS,
        *(f"--deselect={test}" for test in leg.deselect),
    ]
    # pytest's `pythonpath` names examples/, which mutmut's copy lacks
    # unless told to copy it.
    assert _mutmut_list(section["also_copy"]) == ["examples/"]
    assert section["process_isolation"] == "forkserver"
    assert section["on_dependency_change"] == "warn"


def test_every_mutant_runs_in_process_without_a_deadline():
    """An xdist worker imports the unmutated source, so it would catch
    nothing; a Hypothesis deadline would count a slower mutant as caught."""
    parser = configparser.ConfigParser()
    parser.read_string(_script().config_text("helpers"))
    args = _mutmut_list(parser["mutmut"]["pytest_add_cli_args"])
    assert not {"-n", "--numprocesses", "--dist"} & set(args), args
    assert not any(a.startswith(("-n", "--numprocesses=")) for a in args), args
    profile = args[args.index("--hypothesis-profile") + 1]
    assert settings.get_profile(profile).deadline is None


def test_the_legs_to_run():
    script = _script()
    assert json.loads(script.legs_json("all")) == sorted(script.LEGS)
    assert json.loads(script.legs_json("")) == sorted(script.LEGS)
    assert json.loads(script.legs_json("helpers")) == ["helpers"]
    with pytest.raises(SystemExit, match="no leg 'nope'"):
        script.legs_json("nope")


_RESULTS = """\
    mushin._packing.x_pin_gpu_round_robin__mutmut_1: survived
    mushin._packing.x_pin_gpu_round_robin__mutmut_2: killed
    mushin.workflows.xǁMultiRunMetricsWorkflowǁrun__mutmut_3: no tests
    mushin._show.x_show__mutmut_9: not checked
"""


def test_results_are_read_by_name():
    assert _script().parse_results(_RESULTS) == {
        "mushin._packing.x_pin_gpu_round_robin__mutmut_1": "survived",
        "mushin._packing.x_pin_gpu_round_robin__mutmut_2": "killed",
        "mushin.workflows.xǁMultiRunMetricsWorkflowǁrun__mutmut_3": "no tests",
        "mushin._show.x_show__mutmut_9": "not checked",
    }


def test_a_mutants_function_is_named_readably():
    script = _script()
    assert (
        script.function_of("mushin._packing.x_pin_gpu_round_robin__mutmut_12")
        == "mushin._packing.pin_gpu_round_robin"
    )
    assert (
        script.function_of("mushin.workflows.xǁMultiRunMetricsWorkflowǁrun__mutmut_3")
        == "mushin.workflows.MultiRunMetricsWorkflow.run"
    )


def _shown(number: int, first_line: int) -> str:
    return (
        f"# mushin._packing.x_pin_gpu_round_robin__mutmut_{number}: survived\n"
        "--- src/mushin/_packing.py\n"
        "+++ src/mushin/_packing.py\n"
        f"@@ -{first_line},7 +{first_line},7 @@\n"
        "     constraint).\n"
        '     """\n'
        "-    if num_gpus < 1:\n"
        "+    if num_gpus <= 1:\n"
        '         raise ValueError(f"num_gpus must be >= 1; got {num_gpus}")\n'
    )


def test_a_survivor_keeps_its_key_when_code_moves_or_mutmut_renumbers():
    """Last week's survivor is not new this week because lines were added
    above it, or because mutmut numbered the function's mutants afresh."""
    script = _script()
    week1 = script.key_of(
        "mushin._packing.x_pin_gpu_round_robin__mutmut_1", _shown(1, 44)
    )
    week2 = script.key_of(
        "mushin._packing.x_pin_gpu_round_robin__mutmut_7", _shown(7, 61)
    )
    assert week1 == week2
    assert script.change_of(_shown(1, 44)) == (
        "-    if num_gpus < 1:\n+    if num_gpus <= 1:"
    )


# `mutmut show` of the two mutants that turn one of `_manifest_mtime`'s two
# `return 0.0` into `return 1.0` (mutmut 3.10, as it printed them).
_FIRST_RETURN = (
    "# mushin._show.x__manifest_mtime__mutmut_8: survived\n"
    "--- src/mushin/_show.py\n"
    "+++ src/mushin/_show.py\n"
    "@@ -8,7 +8,7 @@\n"
    "     if manifest is None:\n"
    "         manifest = Manifest.load_or_new(root, [])\n"
    "     if not manifest.cells:\n"
    "-        return 0.0\n"
    "+        return 1.0\n"
    "     try:\n"
    "         return (root / MANIFEST_FILE).stat().st_mtime\n"
    "     except FileNotFoundError:  # removed since it was read: none to go by\n"
)
_SECOND_RETURN = (
    "# mushin._show.x__manifest_mtime__mutmut_10: survived\n"
    "--- src/mushin/_show.py\n"
    "+++ src/mushin/_show.py\n"
    "@@ -12,4 +12,4 @@\n"
    "     try:\n"
    "         return (root / MANIFEST_FILE).stat().st_mtime\n"
    "     except FileNotFoundError:  # removed since it was read: none to go by\n"
    "-        return 0.0\n"
    "+        return 1.0\n"
)


def test_the_same_change_at_two_sites_of_a_function_has_two_keys():
    """Both of `_manifest_mtime`'s `return 0.0` can turn into `return 1.0`:
    one key for both would report only one of them, and never the second
    once the first had survived a week. The lines next to each tell them
    apart, and still do once code above moves and mutmut renumbers."""
    script = _script()
    first = script.key_of("mushin._show.x__manifest_mtime__mutmut_8", _FIRST_RETURN)
    second = script.key_of("mushin._show.x__manifest_mtime__mutmut_10", _SECOND_RETURN)
    assert script.change_of(_FIRST_RETURN) == script.change_of(_SECOND_RETURN)
    assert first != second
    assert script.site_of(_FIRST_RETURN) == (
        "     if not manifest.cells:\n"
        "-        return 0.0\n"
        "+        return 1.0\n"
        "     try:"
    )
    # The last line of the function has no line below it.
    assert script.site_of(_SECOND_RETURN).endswith("+        return 1.0")
    moved = _FIRST_RETURN.replace("@@ -8,7 +8,7 @@", "@@ -11,7 +11,7 @@")
    renumbered = moved.replace("__mutmut_8:", "__mutmut_9:")
    assert script.key_of("mushin._show.x__manifest_mtime__mutmut_9", renumbered) == (
        first
    )


def test_a_change_at_another_site_is_new_though_the_same_change_survived(
    tmp_path, monkeypatch
):
    """Last week the first `return 0.0` survived as `return 1.0`; this week
    the second does too, and that is the one reported. Two survivors whose
    change and neighbours are the same are both kept, apart."""
    script = _script()
    shown = {"mushin._show.x__manifest_mtime__mutmut_8": _FIRST_RETURN}

    def fake_mutmut(*args):
        if args[0] == "results":
            return "".join(f"    {name}: survived\n" for name in shown)
        return shown[args[1]]

    monkeypatch.setattr(script, "_mutmut", fake_mutmut)
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("GITHUB_STEP_SUMMARY", raising=False)
    _write(tmp_path / "mutants" / "mutmut-stats.json", "{}")
    script.report("views", tmp_path / "none", tmp_path / "week1")

    shown["mushin._show.x__manifest_mtime__mutmut_10"] = _SECOND_RETURN
    script.report("views", tmp_path / "week1", tmp_path / "week2")
    new = (tmp_path / "week2" / "new-survivors.md").read_text("utf-8")
    assert "1 new survivor(s)" in new
    assert "x__manifest_mtime__mutmut_10" in new
    assert "__mutmut_8`" not in new

    # The same change between the same lines, twice: both kept.
    shown = {
        "mushin._show.x__manifest_mtime__mutmut_2": _FIRST_RETURN,
        "mushin._show.x__manifest_mtime__mutmut_11": _FIRST_RETURN,
    }
    script.report("views", tmp_path / "none", tmp_path / "twice")
    kept = json.loads((tmp_path / "twice" / "survivors.json").read_text("utf-8"))
    assert sorted(entry["name"] for entry in kept.values()) == [
        "mushin._show.x__manifest_mtime__mutmut_11",
        "mushin._show.x__manifest_mtime__mutmut_2",
    ]


def test_only_survivors_last_week_lacked_are_new():
    script = _script()
    current = {"a": {}, "b": {}, "c": {}}
    assert script.new_survivors(current, {"a": {}, "z": {}}) == ["b", "c"]
    assert script.new_survivors(current, dict(current)) == []
    # A first run records and reports nothing.
    assert script.new_survivors(current, None) == []


def _write(path: Path, text: str = "x") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, "utf-8")
    return path


def test_only_mutmuts_state_is_carried_between_runs(tmp_path):
    """A mutated copy restored from last week is newer than this checkout's
    source, so mutmut would take it as current and test last week's code:
    only the stats and the per-file verdicts are kept."""
    script = _script()
    old = tmp_path / "old" / "mutants"
    _write(old / "mutmut-stats.json", "{}")
    _write(old / "src" / "mushin" / "_packing.py.meta", "{}")
    _write(old / "src" / "mushin" / "_packing.py", "stale mutated copy")
    _write(old / "tests" / "test_packing.py", "stale test copy")
    new = tmp_path / "new" / "mutants"
    assert script.copy_state(old, new) == 2
    assert sorted(p.relative_to(new).as_posix() for p in new.rglob("*.*")) == [
        "mutmut-stats.json",
        "src/mushin/_packing.py.meta",
    ]
    assert script.copy_state(tmp_path / "missing", new) == 0


def test_the_report_names_new_survivors_and_saves_the_state(tmp_path, monkeypatch):
    script = _script()
    shown = {
        "mushin._packing.x_pin_gpu_round_robin__mutmut_1": _shown(1, 44),
        "mushin._packing.x_pin_gpu_round_robin__mutmut_5": _shown(5, 44).replace(
            "<= 1", "< 2"
        ),
    }
    results = "".join(f"    {name}: survived\n" for name in shown) + (
        "    mushin._packing.x_pin_gpu_round_robin__mutmut_2: killed\n"
    )

    def fake_mutmut(*args):
        if args[0] == "results":
            return results
        assert args[0] == "show"
        return shown[args[1]]

    monkeypatch.setattr(script, "_mutmut", fake_mutmut)
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("GITHUB_STEP_SUMMARY", raising=False)
    _write(tmp_path / "mutants" / "mutmut-stats.json", "{}")
    _write(tmp_path / "mutants" / "src" / "mushin" / "_packing.py.meta", "{}")

    # The first run records both survivors and reports neither.
    script.report("helpers", tmp_path / "none", tmp_path / "week1")
    week1 = json.loads((tmp_path / "week1" / "survivors.json").read_text("utf-8"))
    assert len(week1) == 2
    assert not (tmp_path / "week1" / "new-survivors.md").exists()
    assert (tmp_path / "week1" / "mutants" / "mutmut-stats.json").is_file()
    assert "none reported" in (tmp_path / "week1" / "summary.md").read_text("utf-8")

    # Next week one of them survives renumbered and a new one appears.
    shown = {
        "mushin._packing.x_pin_gpu_round_robin__mutmut_3": _shown(3, 50),
        "mushin._packing.x_pin_gpu_round_robin__mutmut_8": _shown(8, 50).replace(
            "<= 1", "!= 1"
        ),
    }
    results = "".join(f"    {name}: survived\n" for name in shown)
    script.report("helpers", tmp_path / "week1", tmp_path / "week2")
    new = (tmp_path / "week2" / "new-survivors.md").read_text("utf-8")
    assert "1 new survivor(s)" in new
    assert "x_pin_gpu_round_robin__mutmut_8" in new
    assert "+    if num_gpus != 1:" in new
    assert "__mutmut_3" not in new


def test_the_mutation_workflow_runs_weekly_on_demand_and_on_its_own_changes():
    on = _workflow()[True]  # YAML 1.1 reads the `on` key as a boolean
    [schedule] = on["schedule"]
    minute, hour, day, month, weekday = schedule["cron"].split()
    assert (day, month) == ("*", "*") and weekday.isdigit()
    assert set(on["workflow_dispatch"]["inputs"]) == {"leg", "fresh"}
    assert sorted(on["pull_request"]["paths"]) == [
        ".github/workflows/mutation.yml",
        "scripts/mutation.py",
    ]


def test_the_mutation_jobs_write_nothing_but_the_reports_issue():
    workflow = _workflow()
    assert workflow["permissions"] == {"contents": "read"}
    jobs = workflow["jobs"]
    assert "permissions" not in jobs["legs"]
    assert jobs["mutate"]["permissions"] == {"contents": "read", "actions": "read"}
    assert jobs["report"]["permissions"] == {"issues": "write"}
    # Only a run on main files issues; a pull request's run tries the leg.
    condition = jobs["report"]["if"]
    assert "github.ref == 'refs/heads/main'" in condition
    assert "github.event_name != 'pull_request'" in condition


def test_the_mutation_legs_come_from_the_script():
    jobs = _workflow()["jobs"]
    [step] = [s for s in jobs["legs"]["steps"] if s.get("id") == "legs"]
    assert "python3 scripts/mutation.py legs --only" in step["run"]
    matrix = jobs["mutate"]["strategy"]["matrix"]
    assert matrix == {"leg": "${{ fromJSON(needs.legs.outputs.legs) }}"}


def test_mutmut_is_pinned_once_and_every_run_uses_the_pin():
    workflow = _workflow()
    assert re.fullmatch(r"mutmut==\d+\.\d+\.\d+", workflow["env"]["MUTMUT"])
    text = (ROOT / ".github" / "workflows" / "mutation.yml").read_text("utf-8")
    # The run steps, and the reproduce line the issue prints.
    pins = re.findall(r"--with (\S+)", text)
    assert len(pins) >= 3 and {w.strip('"') for w in pins} == {"$MUTMUT"}, pins


def test_the_legs_run_one_python_and_the_reproduce_lines_name_it():
    """The legs run on the Python in the workflow's env (3.13, whose parser
    reads mutmut's mutated files many times faster than 3.14's: see the
    comment there), with the two extras the suite needs (`tests/conftest.py`
    stops without them), and a mutant reproduced by hand from the issue or
    from AGENTS.md runs on that same Python and those extras."""
    workflow = _workflow()
    python = workflow["env"]["PYTHON"]
    assert re.fullmatch(r"3\.\d+", python), python
    [sync] = [
        s
        for s in workflow["jobs"]["mutate"]["steps"]
        if s.get("run", "").startswith("uv sync")
    ]
    assert sync["run"] == 'uv sync --extra eval --extra lightning --python "$PYTHON"'
    text = (ROOT / ".github" / "workflows" / "mutation.yml").read_text("utf-8")
    assert re.findall(r"--python (\S+)", text) == ['"$PYTHON"', "$PYTHON"]
    # Every other uv call runs in the environment the sync made.
    runs = [line for line in text.splitlines() if re.search(r"\buv run\b", line)]
    assert runs and all(
        "--no-sync" in line or "--python $PYTHON" in line for line in runs
    ), runs
    [reproduce] = [line for line in runs if "mutmut run 'NAME'" in line]
    assert "uv run --extra eval --extra lightning --python $PYTHON " in reproduce
    agents = (ROOT / "AGENTS.md").read_text("utf-8")
    assert re.findall(r"uv run [^\n]*mutmut run", agents) == [
        f"uv run --extra eval --extra lightning --python {python} "
        "--with mutmut==<version in mutation.yml> mutmut run"
    ]


_REPO = {"id": 1}
_FORK = {"id": 2}


def _run(run_id, event="schedule", branch="main", head=_REPO):
    return {
        "id": run_id,
        "event": event,
        "head_branch": branch,
        "head_repository": head,
        "repository": _REPO,
    }


def _artifact(run_id, created, expired=False):
    return {
        "expired": expired,
        "created_at": created,
        "workflow_run": {"id": run_id, "head_branch": "main"},
    }


def test_the_state_comes_from_the_newest_scheduled_or_dispatched_run_on_main():
    """A fork's pull request from a branch it named main saves its artifact
    under a head branch of "main" too; neither it nor any other pull
    request's run is a run on main, whose state the next week goes on from."""
    script = _script()
    runs = {
        "workflow_runs": [
            _run(10),
            _run(11, event="workflow_dispatch"),
            _run(12, event="pull_request", head=_FORK),
            _run(13, event="pull_request"),
            _run(14, event="workflow_dispatch", branch="feature"),
            _run(15, head=_FORK),
            _run(16, event="pull_request", head=None),
        ]
    }

    def newest(*artifacts):
        return script.previous_run({"artifacts": list(artifacts)}, runs)

    older, newer = "2026-11-21T05:40:00Z", "2026-11-28T05:40:00Z"
    assert newest(_artifact(10, older), _artifact(11, newer)) == 11
    assert newest(_artifact(11, older), _artifact(10, newer)) == 10
    # Each run that is not one on this repository's main is passed over,
    # however new its artifact.
    for other in (12, 13, 14, 15, 16):
        assert newest(_artifact(10, older), _artifact(other, newer)) == 10, other
        assert newest(_artifact(other, newer)) is None, other
    # So is an expired artifact, and a run the listing of runs leaves out.
    assert newest(_artifact(10, older), _artifact(11, newer, expired=True)) == 10
    assert newest(_artifact(10, older), _artifact(99, newer)) == 10
    assert newest() is None


def test_the_previous_command_prints_the_run_or_nothing(tmp_path, capsys):
    script = _script()
    runs = tmp_path / "runs.json"
    runs.write_text(json.dumps({"workflow_runs": [_run(10)]}), "utf-8")
    artifacts = tmp_path / "artifacts.json"
    args = ["previous", "--artifacts", str(artifacts), "--runs", str(runs)]
    artifacts.write_text(
        json.dumps({"artifacts": [_artifact(10, "2026-11-28T05:40:00Z")]}), "utf-8"
    )
    script.main(args)
    assert capsys.readouterr().out == "10\n"
    artifacts.write_text(json.dumps({"artifacts": []}), "utf-8")
    script.main(args)
    assert capsys.readouterr().out == ""


def test_the_state_is_restored_only_from_main_and_outlives_a_missed_week():
    steps = _workflow()["jobs"]["mutate"]["steps"]
    [fetch] = [s for s in steps if s.get("name") == "Fetch the previous run's state"]
    # The run is chosen by previous_run (tested above), from the leg's
    # artifacts and this workflow's runs on main.
    assert "actions/artifacts?name=mutation-$LEG" in fetch["run"]
    assert "actions/workflows/mutation.yml/runs?branch=main" in fetch["run"]
    assert "run_id=$(python3 scripts/mutation.py previous" in fetch["run"]
    assert "scripts/mutation.py restore" in fetch["run"]
    [save] = [
        s for s in steps if s.get("uses", "").startswith("actions/upload-artifact")
    ]
    assert save["with"]["name"] == "mutation-${{ matrix.leg }}"
    assert '--name "mutation-$LEG"' in fetch["run"]
    # Longer than two weekly runs apart, so one failed week loses nothing.
    assert save["with"]["retention-days"] >= 15
    assert save["with"]["path"] == "mutation-state/"


def test_the_trampoline_module_was_checked_with_the_pinned_mutmut():
    """tests/_mutation_run.py names the module mutmut's mutated code imports
    its trampolines from; a mutmut bump has to check that name again."""
    import _mutation_run

    assert _mutation_run.CHECKED_WITH == _workflow()["env"]["MUTMUT"]
    assert not _mutation_run.calls_are_trampolined()


def _is_the_trampoline_guard(node: ast.AST) -> bool:
    """``if not calls_are_trampolined():``"""
    return (
        isinstance(node, ast.If)
        and isinstance(node.test, ast.UnaryOp)
        and isinstance(node.test.op, ast.Not)
        and isinstance(node.test.operand, ast.Call)
        and isinstance(node.test.operand.func, ast.Name)
        and node.test.operand.func.id == "calls_are_trampolined"
    )


def _unguarded_location_checks(source: str) -> list[int]:
    """Lines comparing a warning's ``.filename`` outside the guard."""
    tree = ast.parse(source)
    parents = {
        child: parent
        for parent in ast.walk(tree)
        for child in ast.iter_child_nodes(parent)
    }
    lines = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Compare):
            continue
        if not any(
            isinstance(n, ast.Attribute) and n.attr == "filename"
            for n in ast.walk(node)
        ):
            continue
        ancestor = node
        while ancestor in parents and not _is_the_trampoline_guard(ancestor):
            ancestor = parents[ancestor]
        if not _is_the_trampoline_guard(ancestor):
            lines.append(node.lineno)
    return sorted(lines)


def test_the_location_scan_finds_an_unguarded_check():
    source = (
        "def test_a():\n"
        "    assert w.filename == __file__\n"
        "    if not calls_are_trampolined():\n"
        "        assert all(w.filename == __file__ for w in seen)\n"
        "    if calls_are_trampolined():\n"
        "        assert (w.filename, w.lineno) == (__file__, 3)\n"
        "    assert {Path(w.filename).name for w in seen} == {'t.py'}\n"
    )
    assert _unguarded_location_checks(source) == [2, 6, 7]


@pytest.mark.parametrize("name", sorted(_script().LEGS))
def test_a_legs_tests_check_where_a_warning_points_outside_mutation_only(name):
    """mutmut calls every function of a mutated module through a trampoline,
    so a warning's stacklevel names mutmut's trampoline.py there: a test
    asserting the file a warning names fails on unmutated code, and mutmut's
    stats run then stops the whole leg. Such an assertion goes under
    ``if not calls_are_trampolined():`` (tests/_mutation_run.py)."""
    found = {
        path: lines
        for path in _script().LEGS[name].tests
        if (lines := _unguarded_location_checks((ROOT / path).read_text("utf-8")))
    }
    assert found == {}
