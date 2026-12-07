# Copyright 2023, MASSACHUSETTS INSTITUTE OF TECHNOLOGY
# SPDX-License-Identifier: MIT
"""The weekly mutation run (.github/workflows/mutation.yml): its legs, the
mutmut configuration of each, and the report that names new survivors.

    python scripts/mutation.py legs [--only LEG]
        Print the legs to run, as the JSON list the workflow's matrix reads,
        so the list of legs lives here alone.

    python scripts/mutation.py config LEG
        Write ``setup.cfg``'s ``[mutmut]`` section for LEG. mutmut reads
        ``[tool.mutmut]`` from pyproject.toml when it is there, and setup.cfg
        otherwise; pyproject.toml has none, so each leg can have its own.

    python scripts/mutation.py previous --artifacts FILE --runs FILE
        Print the id of the run whose state a leg goes on from (nothing when
        there is none), from the GitHub API's listing of the leg's artifacts
        and of this workflow's runs on main.

    python scripts/mutation.py restore --previous DIR
        Put the previous run's mutmut state (``DIR/mutants``) in place.

    python scripts/mutation.py run LEG --cap-minutes M --grace-minutes G -- COMMAND
        Run COMMAND (mutmut) in a process group of its own, interrupt the
        group at M minutes as Ctrl-C would, and kill it G minutes later if it
        has not stopped. A leg stopped at its cap succeeds; one that ends
        before it exits with its command's status.

    python scripts/mutation.py report LEG --previous DIR --out DIR
        Read mutmut's verdicts (``mutmut results``) and each survivor's diff
        (``mutmut show``), write ``survivors.json`` and a Markdown summary to
        ``--out``, and name the survivors that the previous run's
        ``survivors.json`` (under ``--previous``, if any) did not hold, in
        ``new-survivors.json`` (the summary's Markdown blocks). Copy this
        run's mutmut state to ``--out/mutants`` for the next run.

    python scripts/mutation.py bodies --out DIR [--note TEXT] REPORT...
        Pack the blocks of every leg's ``new-survivors.json``, then TEXT, into
        as few issue bodies as hold them (``DIR/001.md``, ...), so the report
        job files every new survivor, however many there are.

A mutant that survives is a change to the code that no selected test notices.
The report files only the new ones: an equivalent mutant (no input tells it
from the original) survives every week, and a weekly issue that repeated
them would be one nobody reads.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import signal
import subprocess
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class Leg:
    """The modules one leg mutates and the test files that judge them.

    Each leg runs mutmut once, alone on its runner, under GitHub's six-hour
    job limit, so a leg is a group of modules whose tests are few enough for
    that. A test only catches a mutant it runs in mutmut's own process: the
    test files here run mushin in-process (the basic launcher). Tests that
    start a subprocess (submitit, DDP, notebooks, the CLI, the examples)
    import the unmutated source and can catch nothing, so they are left out.
    """

    mutate: tuple[str, ...]
    tests: tuple[str, ...]
    # Tests of these files that read mushin's source text (a scan of every
    # module for non-ASCII strings, say). mutmut's copy of a mutated module
    # holds every one of its mutants at once, and the trampolines that switch
    # between them, whichever mutant is running: no mutant changes the text
    # such a test reads, so it can catch none, and that text fails it on
    # unmutated code, which stops the leg. Changing this list changes
    # `pytest_add_cli_args`, which mutmut fingerprints: the leg's next run
    # re-tests every mutant.
    deselect: tuple[str, ...] = ()


LEGS: dict[str, Leg] = {
    "resume": Leg(
        mutate=(
            "src/mushin/_resume.py",
            "src/mushin/_sweep_io.py",
            "src/mushin/_provenance.py",
        ),
        tests=(
            "tests/test_resume.py",
            "tests/test_resume_code_identity.py",
            "tests/test_resume_failed_records.py",
            "tests/test_resume_project_code.py",
            "tests/test_resume_set_aside.py",
            "tests/test_regressions_code_record_modules.py",
            "tests/test_regressions_code_record_notebook.py",
            "tests/test_regressions_code_record_script.py",
            "tests/test_regressions_resume_io.py",
            "tests/test_regressions_resume_io_batches.py",
            "tests/test_regressions_resume_io_failures.py",
            "tests/test_regressions_resume_io_reload.py",
            "tests/test_regressions_resume_io_resume.py",
            "tests/test_sweep_io.py",
            "tests/test_reload_damaged_files.py",
            "tests/test_recorded_metrics.py",
            "tests/test_cache_dir.py",
            "tests/test_provenance.py",
            "tests/test_regressions_hydra_provenance.py",
            "tests/test_latest_run_dirs.py",
            "tests/test_cell_sidecar_job_fields.py",
            "tests/test_sample.py",
        ),
    ),
    "views": Leg(
        mutate=(
            "src/mushin/_show.py",
            "src/mushin/export.py",
            "src/mushin/_jobs.py",
            "src/mushin/_collect.py",
            "src/mushin/_console.py",
        ),
        tests=(
            "tests/test_show.py",
            "tests/test_show_progress.py",
            "tests/test_best.py",
            "tests/test_diff.py",
            "tests/test_export.py",
            "tests/test_collect.py",
            "tests/test_regressions_views.py",
            "tests/test_regressions_views_mcp.py",
            "tests/test_console_encoding.py",
            "tests/test_warn_best_effort.py",
            "tests/test_notes_tags.py",
            "tests/test_review_fixes.py",
        ),
        deselect=(
            "tests/test_console_encoding.py::test_runtime_string_literals_are_ascii",
            "tests/test_console_encoding.py::test_mushin_reads_and_writes_text_files_as_utf8",
        ),
    ),
    "hydra": Leg(
        mutate=(
            "src/mushin/_hydra.py",
            "src/mushin/_zen.py",
            "src/mushin/_hydra_yaml.py",
        ),
        tests=(
            "tests/test_zen.py",
            "tests/test_regressions_hydra.py",
            "tests/test_regressions_hydra_zen.py",
            "tests/test_regressions_hydra_yaml.py",
            "tests/test_hydra_yaml_read.py",
            "tests/test_no_libyaml.py",
            "tests/test_interpolated_overrides.py",
            "tests/test_multirun_on_installed_hydra.py",
            "tests/test_hydra_yaml_zen_contract.py",
            "tests/test_hydra_launch_contract.py",
            "tests/test_hydra_resolve_contract.py",
        ),
    ),
    "workflows": Leg(
        mutate=(
            "src/mushin/workflows.py",
            "src/mushin/_sweep_decorator.py",
            "src/mushin/_validate.py",
        ),
        tests=(
            "tests/test_workflows.py",
            "tests/test_sweep_decorator.py",
            "tests/test_regressions_overrides.py",
            "tests/test_regressions_overrides_grid.py",
            "tests/test_regressions_overrides_interpolation.py",
            "tests/test_override_grid.py",
            "tests/test_override_validation.py",
            "tests/test_validate_on_run.py",
            "tests/test_metric_coercion.py",
            "tests/test_coord_from_metrics.py",
            "tests/test_dry_run.py",
            "tests/test_cell_count_gate.py",
            "tests/test_max_total_seconds.py",
            "tests/test_guard.py",
            "tests/test_review_fixes.py",
            "tests/test_sweep_resilience_integration.py",
            "tests/test_lazy_annotations.py",
        ),
    ),
    "helpers": Leg(
        mutate=(
            "src/mushin/_packing.py",
            "src/mushin/_slurm.py",
            "src/mushin/_utils.py",
            "src/mushin/_extras.py",
        ),
        tests=(
            "tests/test_packing.py",
            "tests/test_slurm_helper.py",
            "tests/test_utils.py",
        ),
    ),
}

# What every leg passes to pytest. `fast` turns Hypothesis's deadline off (a
# mutant may be slower, and a deadline would count that as a kill), and under
# CI it is derandomized, so a verdict is the same each week. No `-n`: an
# xdist worker imports the unmutated source, so it would catch nothing.
PYTEST_ARGS = ("-p", "no:cacheprovider", "--hypothesis-profile", "fast")


def pytest_args(leg: str) -> tuple[str, ...]:
    """What ``leg`` passes to every pytest run mutmut starts."""
    # `--deselect=ID`, one argument: mutmut hands pytest each line of the
    # configuration as one argument.
    return PYTEST_ARGS + tuple(f"--deselect={test}" for test in LEGS[leg].deselect)


def config_text(leg: str) -> str:
    """setup.cfg's ``[mutmut]`` section for ``leg``."""
    spec = LEGS[leg]

    def listed(values: tuple[str, ...]) -> str:
        return "".join(f"\n    {v}" for v in values)

    return (
        "[mutmut]\n"
        f"only_mutate ={listed(spec.mutate)}\n"
        # The stats run (which tests reach which function) runs these; each
        # mutant then runs the ones that reached its function.
        f"pytest_add_cli_args_test_selection ={listed(spec.tests)}\n"
        f"pytest_add_cli_args ={listed(pytest_args(leg))}\n"
        # pytest's `pythonpath` names examples/ (pyproject.toml), and mutmut
        # runs the tests from its copy of the tree, which holds tests/ but not
        # examples/ unless told.
        "also_copy =\n    examples/\n"
        # Fork each mutant from a server process that never imported torch:
        # torch is not fork-safe once imported (mutmut's own advice).
        "process_isolation = forkserver\n"
        # Keep the verdicts when uv.lock or pyproject.toml changed. mutmut
        # re-tests a mutant whenever its function, or a test file that reached
        # it, changed, but it cannot see what a dependency bump changes;
        # `rerun` would reset every leg on most weeks (Dependabot bumps the
        # lock weekly), and the slowest legs would then never finish. A run
        # dispatched with `fresh` starts from no state.
        "on_dependency_change = warn\n"
    )


# `mutmut results` prints one `    <name>: <status>` line per mutant.
_RESULT_LINE = re.compile(r"^\s*(?P<name>\S+): (?P<status>[a-z][a-z ]*)$")
_MUTANT_SUFFIX = re.compile(r"__mutmut_\d+$")


def parse_results(text: str) -> dict[str, str]:
    """Map each mutant's name to its status, from ``mutmut results --all true``."""
    results = {}
    for line in text.splitlines():
        match = _RESULT_LINE.match(line)
        if match:
            results[match["name"]] = match["status"].strip()
    return results


def function_of(name: str) -> str:
    """The mutated function of a mutant's name, readable: mutmut names
    ``mushin._packing.x_pin_gpu_round_robin__mutmut_1`` and, for a method,
    ``mushin.workflows.xǁClassǁmethod__mutmut_3``."""
    base = _MUTANT_SUFFIX.sub("", name)
    module, _, func = base.rpartition(".")
    if func.startswith("xǁ"):
        func = func[len("xǁ") :].replace("ǁ", ".")
    elif func.startswith("x_"):
        func = func[len("x_") :]
    return f"{module}.{func}" if module else func


def _hunk_lines(show_text: str) -> list[str]:
    """The lines of ``mutmut show``'s diff below its ``@@`` header: the
    function's lines around the change (a space first) and the lines the
    mutant removes and adds."""
    lines = show_text.splitlines()
    starts = [i for i, line in enumerate(lines) if line.startswith("@@")]
    if not starts:
        return []
    return [line for line in lines[starts[0] + 1 :] if line[:1] in (" ", "+", "-")]


def change_of(show_text: str) -> str:
    """The lines a mutant removes and adds, from ``mutmut show``, without the
    file headers, the hunk's line numbers or its context: what a report
    shows of the mutant."""
    return "\n".join(line for line in _hunk_lines(show_text) if line[0] in "+-")


def site_of(show_text: str) -> str:
    """The lines a mutant removes and adds, with the function's unchanged
    line just above and just below them where it has them. Two identical
    changes in one function (both of its ``return 0.0`` turned into
    ``return 1.0``) are told apart by those neighbours; the hunk's line
    numbers or the mutant's number would tell them apart too, but change
    when code above moves or mutmut renumbers its mutants."""
    hunk = _hunk_lines(show_text)
    changed = [i for i, line in enumerate(hunk) if line[0] in "+-"]
    if not changed:
        return ""
    first, last = changed[0], changed[-1]
    return "\n".join(hunk[max(first - 1, 0) : last + 2])


def key_of(name: str, show_text: str) -> str:
    """A survivor's identity across weeks: its function and its site (its
    change and the lines either side)."""
    return f"{function_of(name)}\n{site_of(show_text)}"


def _number(name: str) -> int:
    """A mutant's number in its function: mutmut numbers them in source
    order."""
    return int(name.rpartition("__mutmut_")[2])


def new_survivors(
    current: dict[str, dict[str, str]], previous: dict[str, dict[str, str]] | None
) -> list[str]:
    """The keys of ``current`` that ``previous`` lacks, sorted. With no
    previous run there is nothing to compare with: the first run records
    what survives and reports none of it."""
    if previous is None:
        return []
    return sorted(set(current) - set(previous))


def _mutmut(*args: str) -> str:
    done = subprocess.run(
        ["mutmut", *args], capture_output=True, text=True, encoding="utf-8"
    )
    if done.returncode != 0:
        sys.stderr.write(done.stdout + done.stderr)
        raise SystemExit(f"mutmut {' '.join(args)} exited {done.returncode}")
    return done.stdout


def summary_blocks(
    leg: str,
    statuses: Counter[str],
    survivors: dict[str, dict[str, str]],
    new: list[str],
    seeded: bool,
) -> list[str]:
    """A leg's summary as Markdown blocks, joined by newlines to read; each
    new survivor's name and diff are one block, so an issue body split
    between blocks never splits one."""
    parts = [f"### Mutation leg `{leg}`", ""]
    parts.append(
        "| status | mutants |\n| --- | --- |\n"
        + "".join(f"| {status} | {n} |\n" for status, n in sorted(statuses.items()))
    )
    if seeded:
        parts.append(
            f"First run with no earlier state: {len(survivors)} survivors "
            "recorded, none reported. Later runs report what survives that "
            "did not survive the run before."
        )
    elif new:
        parts.append(f"{len(new)} new survivor(s):")
        for key in new:
            entry = survivors[key]
            parts.append(f"\n`{entry['name']}`\n\n```diff\n{entry['change']}\n```")
    else:
        parts.append("No new survivors.")
    if statuses.get("not checked"):
        parts.append(
            "\nThe run stopped at its time cap before checking every mutant; "
            "the next run carries this run's verdicts forward and goes on."
        )
    return parts


# An issue's or a comment's body holds at most 65536 characters; a body
# leaves room for the lines the report job puts around it.
BODY_LIMIT = 60000


def _cut(block: str, limit: int) -> str:
    """``block``, cut at a line to fit ``limit`` with a note saying so (and
    its code fence closed): one survivor's diff longer than a body holds,
    which keeps its name, at the block's start."""
    note = "\n(cut here to fit an issue: `mutmut show` prints the rest)"
    kept = block[: limit - len(note) - len("\n```")]
    if "\n" in kept:
        kept = kept[: kept.rindex("\n")]
    fences = sum(line.startswith("```") for line in kept.splitlines())
    return kept + ("\n```" if fences % 2 else "") + note


def issue_bodies(blocks: list[str], limit: int = BODY_LIMIT) -> list[str]:
    """Pack ``blocks``, in order and joined by newlines, into as few bodies
    of at most ``limit`` characters as hold them all.

    A report is never cut short: a survivor it leaves out is in this week's
    state all the same, so no later week would report it."""
    bodies: list[str] = []
    current: str | None = None
    for block in blocks:
        if len(block) > limit:
            block = _cut(block, limit)
        if current is None:
            current = block
        elif len(current) + 1 + len(block) <= limit:
            current = f"{current}\n{block}"
        else:
            bodies.append(current)
            current = block
    if current is not None:
        bodies.append(current)
    return bodies


# mutmut's state between runs: which tests reach which function, and per
# mutated file, each function's hash and each mutant's verdict. Nothing else
# is kept. mutmut takes a mutated copy newer than its source as current (it
# compares mtimes), and a copy restored from an artifact is always newer than
# a fresh checkout: kept, it would test last week's code. Without the copies
# mutmut writes them again, then keeps each verdict whose function's hash is
# unchanged and re-tests the rest.
def state_files(mutants: Path) -> list[Path]:
    if not mutants.is_dir():
        return []
    stats = mutants / "mutmut-stats.json"
    return sorted([*([stats] if stats.is_file() else []), *mutants.rglob("*.meta")])


def copy_state(source: Path, target: Path) -> int:
    """Copy mutmut's state files from ``source`` to ``target`` (both a
    ``mutants`` directory); return how many."""
    files = state_files(source)
    for path in files:
        dest = target / path.relative_to(source)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, dest)
    return len(files)


# The runs whose state a later run may go on from: those of this workflow on
# this repository's main, scheduled or dispatched. A pull request's run runs
# the pull request's copy of the workflow, so what it saves is the pull
# request's to choose; and a fork's pull request from a branch it named
# `main` has a head branch of "main" too, so the branch alone does not tell
# it from a run on main. Taken, its verdicts and survivors would be the
# baseline that the next weekly run's new survivors are counted against.
_STATE_EVENTS = frozenset({"schedule", "workflow_dispatch"})


def previous_run(artifacts: dict, runs: dict) -> int | None:
    """The id of the run whose state a leg goes on from: the newest
    unexpired artifact of those listed that a run in ``runs`` saved on this
    repository's main, from a schedule or a dispatch; ``None`` if none did.

    ``artifacts`` is the API's listing of a leg's artifacts
    (``/actions/artifacts?name=...``), ``runs`` its listing of this
    workflow's runs (``/actions/workflows/mutation.yml/runs``)."""
    trusted = {
        run["id"]
        for run in runs["workflow_runs"]
        if run["event"] in _STATE_EVENTS
        and run["head_branch"] == "main"
        and (run.get("head_repository") or {}).get("id") == run["repository"]["id"]
    }
    saved = [
        artifact
        for artifact in artifacts["artifacts"]
        if not artifact["expired"] and artifact["workflow_run"]["id"] in trusted
    ]
    if not saved:
        return None
    return max(saved, key=lambda artifact: artifact["created_at"])["workflow_run"]["id"]


def legs_json(only: str) -> str:
    """The legs to run, as JSON: every leg, or the one named."""
    if only in ("", "all"):
        return json.dumps(sorted(LEGS))
    if only not in LEGS:
        raise SystemExit(f"no leg {only!r}; the legs are {', '.join(sorted(LEGS))}")
    return json.dumps([only])


def report(leg: str, previous_dir: Path, out_dir: Path) -> None:
    results = parse_results(_mutmut("results", "--all", "true"))
    statuses = Counter(results.values())
    survivors = {}
    in_source_order = sorted(results, key=lambda n: (function_of(n), _number(n)))
    for name in in_source_order:
        if results[name] != "survived":
            continue
        shown = _mutmut("show", name)
        # The same change between the same neighbours, twice in one function,
        # is told apart by its order there; without that, the second would
        # overwrite the first and go unreported.
        key = base = key_of(name, shown)
        repeat = 1
        while key in survivors:
            repeat += 1
            key = f"{base}\n#{repeat}"
        survivors[key] = {
            "name": name,
            "function": function_of(name),
            "change": change_of(shown),
        }

    previous_file = previous_dir / "survivors.json"
    previous = (
        json.loads(previous_file.read_text("utf-8"))
        if previous_file.is_file()
        else None
    )
    new = new_survivors(survivors, previous)

    out_dir.mkdir(parents=True, exist_ok=True)
    copy_state(Path("mutants"), out_dir / "mutants")
    (out_dir / "survivors.json").write_text(
        json.dumps(survivors, indent=1, sort_keys=True), "utf-8"
    )
    blocks = summary_blocks(leg, statuses, survivors, new, previous is None)
    summary = "\n".join(blocks) + "\n"
    (out_dir / "summary.md").write_text(summary, "utf-8")
    if new:
        (out_dir / "new-survivors.json").write_text(json.dumps(blocks), "utf-8")
    step_summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if step_summary:
        with open(step_summary, "a", encoding="utf-8") as f:
            f.write(summary)
    print(summary)


#: What the kernel's log says when it ends a process (its OOM killer above
#: all): a SIGKILL that no process of the run sent shows there.
_KERNEL_KILL = re.compile(r"out of memory|oom-kill|killed process", re.IGNORECASE)


def _signal_group(pgid: int, sig: signal.Signals) -> None:
    try:
        os.killpg(pgid, sig)
    except ProcessLookupError:
        pass  # every process of the group has exited


def _kernel_kills() -> list[str]:
    """The lines of the kernel's log that record a process it ended, or one
    line saying the log could not be read (Ubuntu lets only root read it;
    GitHub's runners give sudo without a password)."""
    for command in (["sudo", "-n", "dmesg", "--ctime"], ["dmesg", "--ctime"]):
        try:
            out = subprocess.run(
                command, capture_output=True, text=True, timeout=30, check=True
            ).stdout
        except (OSError, subprocess.SubprocessError):
            continue
        return [line for line in out.splitlines() if _KERNEL_KILL.search(line)]
    return ["(the kernel's log could not be read)"]


def run_capped(command: list[str], cap_s: float, grace_s: float, leg: str) -> int:
    """Run ``command``, interrupting it at ``cap_s`` seconds as Ctrl-C
    would; return the status the step exits with.

    The command runs in a process group of its own, and the interrupt goes
    to the whole group, as `timeout` sent it: mutmut stops on it, keeping
    every verdict it saved, and its workers ignore it. A run stopped there
    succeeds whatever status its command then ends with, since mutmut wrote
    each verdict as it got it and the report step reads them back; how the
    command ended is printed with a warning, and with what the kernel's log
    says of any process it killed. A command still running ``grace_s``
    seconds after the interrupt is killed, and the step fails: mutmut no
    longer stops on an interrupt. A command that ends before the cap exits
    the step with its own status (128 + N for one killed by signal N, as a
    shell reports it).

    `timeout -s INT 300m mutmut run`, which this replaces, told the cap from
    the command's end only by its exit status: 124, except where its
    command died of SIGKILL, when it was 137. The first leg to reach the cap
    (views, 2026-12-05) stopped cleanly, then its `uv` died of a SIGKILL
    whose sender its log does not show (the leg run locally and stopped at
    its cap ended with 124), and the leg failed though its verdicts were
    saved. Run in its own group, the command cannot take this
    process down with it either.

    Signals this process gets (the runner's SIGINT, then SIGTERM, when the
    job is cancelled) are passed on to the group, as `timeout` passed them,
    since the group no longer gets them with this process's."""
    proc = subprocess.Popen(command, start_new_session=True)

    def forward(signum, frame):
        _signal_group(proc.pid, signal.Signals(signum))

    held = {sig: signal.signal(sig, forward) for sig in (signal.SIGINT, signal.SIGTERM)}
    try:
        return _wait_capped(proc, cap_s, grace_s, leg)
    finally:
        for sig, handler in held.items():
            signal.signal(sig, handler)


def _wait_capped(proc: subprocess.Popen, cap_s: float, grace_s: float, leg: str) -> int:
    try:
        status = proc.wait(timeout=cap_s)
    except subprocess.TimeoutExpired:
        pass
    else:
        return status if status >= 0 else 128 - status
    _signal_group(proc.pid, signal.SIGINT)
    try:
        status = proc.wait(timeout=grace_s)
    except subprocess.TimeoutExpired:
        _signal_group(proc.pid, signal.SIGKILL)
        proc.wait()
        print(
            f"::error::Leg {leg} did not stop within {grace_s:g}s of the "
            f"interrupt at its time cap, and was killed."
        )
        return 1
    print(
        f"::notice::Leg {leg} stopped at its time cap; the next run goes on from here."
    )
    if status != 0:
        how = (
            f"was killed by {signal.Signals(-status).name}"
            if status < 0
            else f"exited with status {status}"
        )
        print(
            f"::warning::After the interrupt at leg {leg}'s time cap, its "
            f"command {how}. The verdicts mutmut saved stand; the report "
            f"step reads them."
        )
        kills = _kernel_kills()
        print("The kernel's log on the processes it killed:")
        print("\n".join(kills) if kills else "(none)")
    return 0


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    legs = commands.add_parser("legs", help="print the legs to run, as JSON")
    legs.add_argument("--only", default="all")
    config = commands.add_parser("config", help="write setup.cfg for a leg")
    config.add_argument("leg", choices=sorted(LEGS))
    prev = commands.add_parser("previous", help="print the run to go on from")
    prev.add_argument("--artifacts", type=Path, required=True)
    prev.add_argument("--runs", type=Path, required=True)
    restore = commands.add_parser("restore", help="restore mutmut's state")
    restore.add_argument("--previous", type=Path, required=True)
    rep = commands.add_parser("report", help="report a leg's survivors")
    rep.add_argument("leg", choices=sorted(LEGS))
    rep.add_argument("--previous", type=Path, required=True)
    rep.add_argument("--out", type=Path, required=True)
    bodies = commands.add_parser("bodies", help="pack the reports into issue bodies")
    bodies.add_argument("--out", type=Path, required=True)
    bodies.add_argument("--note", default="")
    bodies.add_argument("reports", type=Path, nargs="*")
    run = commands.add_parser("run", help="run a leg's mutmut, capped in time")
    run.add_argument("leg", choices=sorted(LEGS))
    run.add_argument("--cap-minutes", type=float, required=True)
    run.add_argument("--grace-minutes", type=float, required=True)
    # What follows `--` is the command `run` runs, cut off before parsing:
    # argparse's REMAINDER, after a positional, takes the options too.
    argv = sys.argv[1:] if argv is None else list(argv)
    command = argv[argv.index("--") + 1 :] if "--" in argv else []
    argv = argv[: argv.index("--")] if "--" in argv else argv
    args = parser.parse_args(argv)
    if args.command == "run":
        if not command:
            parser.error("run: name the command after --")
        sys.exit(
            run_capped(
                command, args.cap_minutes * 60, args.grace_minutes * 60, args.leg
            )
        )
    if args.command == "legs":
        print(legs_json(args.only))
    elif args.command == "config":
        (Path.cwd() / "setup.cfg").write_text(config_text(args.leg), "utf-8")
    elif args.command == "previous":
        run_id = previous_run(
            json.loads(args.artifacts.read_text("utf-8")),
            json.loads(args.runs.read_text("utf-8")),
        )
        if run_id is not None:
            print(run_id)
    elif args.command == "restore":
        n = copy_state(args.previous / "mutants", Path("mutants"))
        print(f"restored {n} state file(s) from {args.previous}")
    elif args.command == "bodies":
        blocks = [
            block
            for path in args.reports
            for block in json.loads(path.read_text("utf-8"))
        ]
        if args.note:
            blocks += ["", args.note]
        args.out.mkdir(parents=True, exist_ok=True)
        packed = issue_bodies(blocks)
        for n, body in enumerate(packed, 1):
            (args.out / f"{n:03d}.md").write_text(body, "utf-8")
        print(f"{len(packed)} issue bod{'y' if len(packed) == 1 else 'ies'}")
    else:
        report(args.leg, args.previous, args.out)


if __name__ == "__main__":
    main()
