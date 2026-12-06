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
import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
import time
from collections import Counter
from functools import cache
from pathlib import Path

import pytest
import yaml
from hypothesis import example, given, settings
from hypothesis import strategies as st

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
    new = _new_survivors(tmp_path / "week2")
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


def _new_survivors(out: Path) -> str:
    """A leg's report of new survivors, as the issue reads it."""
    return "\n".join(json.loads((out / "new-survivors.json").read_text("utf-8")))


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
    assert not (tmp_path / "week1" / "new-survivors.json").exists()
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
    new = _new_survivors(tmp_path / "week2")
    assert "1 new survivor(s)" in new
    assert "x_pin_gpu_round_robin__mutmut_8" in new
    assert "+    if num_gpus != 1:" in new
    assert "__mutmut_3" not in new
    # Each survivor, name and diff, is one block: an issue body ends
    # between blocks, never inside one.
    blocks = json.loads((tmp_path / "week2" / "new-survivors.json").read_text("utf-8"))
    [entry] = [block for block in blocks if "__mutmut_8" in block]
    assert entry.startswith("\n`mushin._packing.x_pin_gpu_round_robin__mutmut_8`")
    assert "+    if num_gpus != 1:" in entry and "new survivor" not in entry


@settings(max_examples=200)
# A block exactly as long as a body, and two that fill one exactly.
@example(blocks=["x" * 40], limit=40)
@example(blocks=["x" * 19, "y" * 20], limit=40)
@given(blocks=st.lists(st.text(max_size=40), max_size=30), limit=st.integers(40, 200))
def test_the_bodies_hold_every_block_in_order_and_each_fits(blocks, limit):
    """No block is longer than a body here, so none is cut: the bodies, read
    one after another, are the report unchanged, and there are no more of
    them than it needs."""
    bodies = _script().issue_bodies(blocks, limit)
    assert all(len(body) <= limit for body in bodies)
    assert "\n".join(bodies) == "\n".join(blocks)
    assert bool(bodies) == bool(blocks)
    for first, second in zip(bodies, bodies[1:]):
        assert len(first) + 1 + len(second) > limit


_CUT = "\n(cut here to fit an issue: `mutmut show` prints the rest)"


def test_a_block_longer_than_a_body_is_cut_at_a_line_and_says_so():
    """One survivor's diff longer than a body holds keeps its name, whole
    lines of its diff, and a closed fence."""
    script = _script()
    head = "\n`mushin._show.x_f__mutmut_1`\n\n```diff\n"
    diff = "\n".join(f"+    value_{j} = {j}" for j in range(100))
    [cut] = script.issue_bodies([f"{head}{diff}\n```"], 300)
    assert len(cut) <= 300
    assert cut.startswith(head) and cut.endswith("\n```" + _CUT)
    kept = cut[len(head) : -len("\n```" + _CUT)]
    assert kept and diff.startswith(kept + "\n")
    # Filled: the next line would not have fit.
    following = diff[len(kept) + 1 :].split("\n", 1)[0]
    assert len(cut) + 1 + len(following) > 300
    # A block with no fence gets none, and one with no line break is cut
    # where it must be.
    [plain] = script.issue_bodies(["x" * 500], 100)
    assert plain == "x" * (100 - len(_CUT) - len("\n```")) + _CUT
    # Nor does inline code that opens a line: a fence is three backticks.
    [inline] = script.issue_bodies(["``ab``\n" * 100], 100)
    assert inline == "\n".join(["``ab``"] * 5) + _CUT


_bash_only = pytest.mark.skipif(
    sys.platform == "win32", reason="the step runs in Linux's bash"
)

_FAKE_GH = """
import json, sys
args = sys.argv[1:]
with open(LOG, "a", encoding="utf-8") as f:
    f.write(json.dumps(args) + "\\n")
if args[:2] == ["issue", "list"]:
    print(ISSUE)
elif args[:2] == ["issue", "create"]:
    print("https://github.com/o/r/issues/77")
"""


def _file_reports(tmp_path, reports, issue="", mutate="success"):
    """Runs the report job's filing step over the legs' reports (each a list
    of blocks), with a fake gh that answers with the open issue's number
    (or none) and logs its calls; returns the step's result and the calls."""
    (tmp_path / "scripts").mkdir()
    shutil.copy(ROOT / "scripts" / "mutation.py", tmp_path / "scripts")
    for leg, blocks in reports.items():
        report = tmp_path / "mutation" / f"mutation-{leg}" / "new-survivors.json"
        _write(report, json.dumps(blocks))
    bin_dir = tmp_path / "bin"
    log = tmp_path / "gh.jsonl"
    source = _FAKE_GH.replace("LOG", repr(str(log))).replace("ISSUE", repr(issue))
    gh = _write(bin_dir / "gh", f"#!{sys.executable}\n{source}")
    python3 = _write(
        bin_dir / "python3", f'#!/bin/sh\nexec {shlex.quote(sys.executable)} "$@"\n'
    )
    for path in (gh, python3):
        path.chmod(0o755)
    [step] = [
        s
        for s in _workflow()["jobs"]["report"]["steps"]
        if s.get("name", "").startswith("File new survivors")
    ]
    done = subprocess.run(
        [shutil.which("bash") or "bash", "-eo", "pipefail", "-c", step["run"]],
        cwd=tmp_path,
        env={
            **os.environ,
            "PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}",
            "RUNNER_TEMP": str(tmp_path / "runner"),
            "RUN_URL": "https://run",
            "MUTATE": mutate,
            "PYTHON": "3.13",
            "MUTMUT": "mutmut==3.10.0",
        },
        capture_output=True,
        text=True,
        check=False,
    )
    assert done.returncode == 0, done.stdout + done.stderr
    lines = log.read_text("utf-8").splitlines() if log.exists() else []
    return done, [json.loads(line) for line in lines]


def _report(leg, count):
    """A leg's report blocks, as report() writes them, of ``count``
    survivors with a diff of 80 lines each."""
    survivors = [
        f"\n`mushin.{leg}.x_f__mutmut_{i}`\n\n```diff\n"
        + "\n".join(f"+    value_{i}_{j} = {j}" for j in range(80))
        + "\n```"
        for i in range(count)
    ]
    return [f"### Mutation leg `{leg}`", "", f"{count} new survivor(s):", *survivors]


def _body(call):
    return call[call.index("--body") + 1]


@_bash_only
def test_a_short_report_opens_one_issue(tmp_path):
    reports = {"helpers": _report("helpers", 2), "views": _report("views", 1)}
    _, calls = _file_reports(tmp_path, reports)
    [label, listed, created] = calls
    assert label[:2] == ["label", "create"] and listed[:2] == ["issue", "list"]
    assert created[:2] == ["issue", "create"]
    body = _body(created)
    for name in (
        "helpers.x_f__mutmut_0",
        "helpers.x_f__mutmut_1",
        "views.x_f__mutmut_0",
    ):
        assert f"`mushin.{name}`" in body
    assert "Triage:" in body and "(part" not in body


@_bash_only
@pytest.mark.parametrize("issue", ["", "12"])
def test_a_long_report_is_filed_whole_over_several_comments(tmp_path, issue):
    """Some 400 survivors are far more than one body holds. Cut short, the
    report would drop those past the cut, which this week's state holds all
    the same, so no later week would report them: each is filed once."""
    reports = {"helpers": _report("helpers", 250), "views": _report("views", 150)}
    assert len("\n".join(reports["helpers"] + reports["views"])) > 10 * 60000
    _, calls = _file_reports(tmp_path, reports, issue=issue)
    posts = calls[2:]
    bodies = [_body(call) for call in posts]
    n = len(bodies)
    assert n > 1 and all(len(body) <= 65536 for body in bodies)
    if issue:
        assert posts[0][:3] == ["issue", "comment", issue]
        assert bodies[0].startswith(f"Found again: https://run (part 1 of {n})\n")
    else:
        assert posts[0][:2] == ["issue", "create"]
        assert f"https://run (part 1 of {n})\n" in bodies[0]
    for i, call in enumerate(posts[1:], 2):
        assert call[:3] == ["issue", "comment", issue or "77"]
        assert _body(call).startswith(f"Continued: https://run (part {i} of {n})\n")
    filed = "\n".join(bodies)
    names = [
        f"`mushin.{leg}.x_f__mutmut_{i}`"
        for leg, count in (("helpers", 250), ("views", 150))
        for i in range(count)
    ]
    assert all(filed.count(name) == 1 for name in names)
    # In the report's order, though there are more than nine bodies.
    assert [filed.index(name) for name in names] == sorted(
        filed.index(name) for name in names
    )


@_bash_only
def test_no_survivors_and_no_failed_leg_files_nothing(tmp_path):
    done, calls = _file_reports(tmp_path, {})
    assert calls == []
    assert "No new survivors and no failed leg." in done.stdout


@_bash_only
@pytest.mark.parametrize("survivors", [0, 1])
def test_a_failed_leg_is_filed_with_or_without_survivors(tmp_path, survivors):
    reports = {"helpers": _report("helpers", 1)} if survivors else {}
    _, calls = _file_reports(tmp_path, reports, issue="12", mutate="failure")
    commented = calls[-1]
    assert commented[:3] == ["issue", "comment", "12"]
    # After a blank line, so it is not read as part of the last survivor.
    note = "\n\nA leg failed before it could report; read the run log."
    assert _body(commented).endswith(note)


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
    assert jobs["report"]["permissions"] == {"contents": "read", "issues": "write"}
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


def test_mutmut_runs_capped_with_time_left_for_the_report():
    """The run step stops mutmut at its cap through the script, and the cap,
    its grace period and the steps after it fit in the job's time: GitHub
    stops a job at its `timeout-minutes`, and a job stopped there saves
    neither the state nor the report."""
    mutate = _workflow()["jobs"]["mutate"]
    [step] = [s for s in mutate["steps"] if s.get("name") == "Run mutmut"]
    words = shlex.split(step["run"].replace("${{ matrix.leg }}", "LEG"))
    assert words[:4] == ["python3", "scripts/mutation.py", "run", "LEG"]
    cut = words.index("--")
    assert words[cut + 1 :] == [
        "uv",
        "run",
        "--no-sync",
        "--with",
        "$MUTMUT",
        "mutmut",
        "run",
    ]
    options = dict(zip(words[4:cut:2], words[5:cut:2]))
    cap, grace = float(options["--cap-minutes"]), float(options["--grace-minutes"])
    # Fifteen minutes for the steps after it: the report runs `mutmut show`
    # once per survivor, and the upload.
    assert cap + grace + 15 <= mutate["timeout-minutes"]


_posix = pytest.mark.skipif(
    sys.platform == "win32", reason="the capped run uses POSIX process groups"
)

#: A cap the stand-in commands below are well past starting within, even on a
#: loaded runner, and one they are not reached by.
_CAP_S, _NO_CAP_S = 2.0, 120.0

#: SIGKILL's number, which is 9 on every POSIX system. Windows' `signal` has
#: no SIGKILL, and the tests below skip there, but pytest builds their
#: parameters while collecting this file on Windows too.
_SIGKILL = 9


def _stand_in(body: str) -> list[str]:
    return [sys.executable, "-c", "import os, signal, sys, time\n" + body]


@_posix
@pytest.mark.parametrize(
    ("body", "status"),
    [
        ("sys.exit(0)", 0),
        ("sys.exit(3)", 3),
        ("os.kill(os.getpid(), signal.SIGKILL)", 128 + _SIGKILL),
    ],
    ids=["passes", "fails", "killed"],
)
def test_a_run_that_ends_before_its_cap_ends_with_its_commands_status(
    body, status, capsys
):
    script = _script()
    assert script.run_capped(_stand_in(body), _NO_CAP_S, 1.0, "views") == status
    assert "time cap" not in capsys.readouterr().out


@_posix
@pytest.mark.parametrize(
    ("on_interrupt", "how"),
    [
        ("sys.exit(0)", None),
        ("sys.exit(5)", "exited with status 5"),
        ("os.kill(os.getpid(), signal.SIGKILL)", "was killed by SIGKILL"),
    ],
    ids=["stops", "stops-failing", "killed-stopping"],
)
def test_a_run_stopped_at_its_cap_succeeds_however_its_command_ends(
    on_interrupt, how, capsys, monkeypatch
):
    """mutmut writes each verdict as it gets it, so a leg interrupted at its
    cap has saved its work however its process ends then; the step says how
    it ended, and what the kernel's log says of a process it killed.
    Regression: the views leg, the first to reach the cap (2026-12-05),
    stopped cleanly and then failed: its `uv` died of SIGKILL, and
    `timeout`, which ran it, exits 137 rather than 124 for a command that
    dies so after the cap."""
    script = _script()
    monkeypatch.setattr(script, "_kernel_kills", lambda: ["[k] Killed process 7"])
    body = (
        "def stop(signum, frame):\n"
        f"    {on_interrupt}\n"
        "signal.signal(signal.SIGINT, stop)\n"
        "time.sleep(60)\n"
        "sys.exit(9)\n"
    )
    assert script.run_capped(_stand_in(body), _CAP_S, 30.0, "views") == 0
    out = capsys.readouterr().out
    assert "::notice::Leg views stopped at its time cap" in out
    if how is None:
        assert "::warning::" not in out and "Killed process" not in out
    else:
        assert f"its command {how}" in out
        assert "[k] Killed process 7" in out


@_posix
def test_a_run_that_does_not_stop_at_its_cap_is_killed_and_fails(tmp_path, capsys):
    pid_file = tmp_path / "pid"
    body = (
        "signal.signal(signal.SIGINT, signal.SIG_IGN)\n"
        f"open({str(pid_file)!r}, 'w').write(str(os.getpid()))\n"
        "time.sleep(60)\n"
    )
    script = _script()
    assert script.run_capped(_stand_in(body), _CAP_S, 0.5, "views") == 1
    assert "::error::Leg views did not stop within 0.5s" in capsys.readouterr().out
    with pytest.raises(ProcessLookupError):  # killed, and reaped
        os.kill(int(pid_file.read_text()), 0)


@_posix
def test_the_interrupt_at_the_cap_reaches_every_process_of_the_command(tmp_path):
    """mutmut runs under `uv run`, which passes on no first interrupt to a
    child in its own process group (a terminal's Ctrl-C reaches both), so
    the interrupt goes to the group: here a child of the command stops on
    it, and the command waits for that child."""
    marker = tmp_path / "child-stopped"
    child = (
        "def stop(signum, frame):\n"
        f"    open({str(marker)!r}, 'w').close()\n"
        "    sys.exit(0)\n"
        "signal.signal(signal.SIGINT, stop)\n"
        "time.sleep(60)\n"
    )
    body = (
        "signal.signal(signal.SIGINT, signal.SIG_IGN)\n"
        "import subprocess\n"
        f"sys.exit(subprocess.run({_stand_in(child)!r}).returncode)\n"
    )
    assert _script().run_capped(_stand_in(body), _CAP_S, 30.0, "views") == 0
    assert marker.exists()


@_posix
@pytest.mark.parametrize("sig", [signal.SIGINT, signal.SIGTERM])
def test_the_runners_signals_reach_the_command(tmp_path, sig):
    """Cancelling a job sends its step SIGINT, then SIGTERM; the command,
    in a process group of its own, gets them through the script, as it got
    them through `timeout`, and its status is the step's."""
    ready, got = tmp_path / "ready", tmp_path / "got"
    body = (
        "def stop(signum, frame):\n"
        f"    open({str(got)!r}, 'w').write(str(signum))\n"
        "    sys.exit(4)\n"
        "signal.signal(signal.SIGINT, stop)\n"
        "signal.signal(signal.SIGTERM, stop)\n"
        f"open({str(ready)!r}, 'w').close()\n"
        "time.sleep(60)\n"
    )
    proc = subprocess.Popen(
        [sys.executable, str(ROOT / "scripts" / "mutation.py"), "run", "views"]
        + ["--cap-minutes", "2", "--grace-minutes", "1", "--", *_stand_in(body)]
    )
    try:
        deadline = time.monotonic() + 60
        while not ready.exists() and time.monotonic() < deadline:
            time.sleep(0.02)
        assert ready.exists()
        proc.send_signal(sig)
        assert proc.wait(timeout=60) == 4
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
    assert got.read_text() == str(int(sig))


def test_the_run_command_needs_a_command_after_the_options(capsys):
    with pytest.raises(SystemExit) as caught:
        _script().main(["run", "views", "--cap-minutes", "1", "--grace-minutes", "1"])
    assert caught.value.code == 2
    assert "name the command after --" in capsys.readouterr().err


def test_the_kernel_log_is_searched_for_the_processes_it_killed(monkeypatch):
    script = _script()
    log = "\n".join(
        [
            "[Sat Dec  5 20:38:30 2026] python3 invoked oom-killer: gfp_mask=0x140cca",
            "[Sat Dec  5 20:38:30 2026] Out of memory: Killed process 4242 (uv)",
            "[Sat Dec  5 20:38:31 2026] eth0: link up",
        ]
    )

    def fake_run(command, **kwargs):
        assert command[-2:] == ["dmesg", "--ctime"]
        return subprocess.CompletedProcess(command, 0, stdout=log)

    monkeypatch.setattr(script.subprocess, "run", fake_run)
    assert script._kernel_kills() == log.splitlines()[:2]

    def unreadable(command, **kwargs):
        raise subprocess.CalledProcessError(1, command)

    monkeypatch.setattr(script.subprocess, "run", unreadable)
    assert script._kernel_kills() == ["(the kernel's log could not be read)"]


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


#: The comment that marks a check of a warning's location which holds in a
#: mutation run too: it compares the location with the first frame outside
#: mushin's package, read off the stack at the ``warnings.warn`` call, and
#: there mutmut's trampoline is that frame.
READ_OFF_THE_STACK = "# location read off the stack"


def _unguarded_location_checks(source: str) -> list[int]:
    """Lines comparing a warning's ``.filename`` outside the guard, other
    than a comparison whose last line carries `READ_OFF_THE_STACK`."""
    tree = ast.parse(source)
    text = source.splitlines()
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
        if READ_OFF_THE_STACK in text[node.end_lineno - 1]:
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
        f"    assert (w.filename, w.lineno) == outside[0]  {READ_OFF_THE_STACK}\n"
        "    assert (w.filename, w.lineno) == outside[0]\n"
    )
    assert _unguarded_location_checks(source) == [2, 6, 7, 9]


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
