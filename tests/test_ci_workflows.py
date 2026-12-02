# Copyright 2023, MASSACHUSETTS INSTITUTE OF TECHNOLOGY
# SPDX-License-Identifier: MIT
"""Keep the CI workflows from passing what they should fail.

Each of these was a way a run could stay green, or a step be skipped, while
something it existed to check went wrong: a matrix leg that could be marked
`continue-on-error`, a suite run on Hypothesis's default deadline (a slow
runner then fails it, and the scheduled job files an issue blaming an
upstream release), a release step skipped whenever a `gh` probe failed, and a
change to a file the suite tests that the `code` filter counted as docs, so
the tests of it never ran.
"""

from __future__ import annotations

import fnmatch
import importlib.util
import os
import re
import shutil
import subprocess
import sys
import textwrap
from functools import cache
from pathlib import Path

import pytest
import yaml
from hypothesis import settings

ROOT = Path(__file__).resolve().parents[1]
WORKFLOWS = sorted((ROOT / ".github" / "workflows").glob("*.yml"))


@cache
def _workflow(name: str) -> dict:
    return yaml.safe_load((ROOT / ".github/workflows" / name).read_text("utf-8"))


def _runs(workflow: dict) -> list[str]:
    return [
        step["run"]
        for job in workflow["jobs"].values()
        for step in job.get("steps", [])
        if "run" in step
    ]


def _suite_runs(text: str) -> list[str]:
    """The commands in ``text`` that run the whole test suite (pytest over
    the `tests/` directory, not a list of its files), each on one line."""
    joined = re.sub(r"\\\n\s*", " ", text)
    suite = re.compile(r"\bpytest\b.*\stests/?(\s|$)")
    return [line for line in joined.splitlines() if suite.search(line)]


def test_every_workflow_is_read():
    assert {p.name for p in WORKFLOWS} >= {"ci.yml", "latest-deps.yml", "nightly.yml"}


@pytest.mark.parametrize("path", WORKFLOWS, ids=lambda p: p.name)
def test_every_suite_run_turns_the_deadline_off(path):
    """Every run of the whole suite names a Hypothesis profile that has no
    per-example deadline; without one Hypothesis applies its 200 ms default."""
    commands = [c for run in _runs(_workflow(path.name)) for c in _suite_runs(run)]
    for command in commands:
        match = re.search(r"--hypothesis-profile (\w+)", command)
        assert match, f"{path.name}: {command}"
        assert settings.get_profile(match.group(1)).deadline is None, command


def test_every_make_suite_run_turns_the_deadline_off():
    text = (ROOT / "Makefile").read_text(encoding="utf-8")
    default = re.search(r"^HYPOTHESIS_PROFILE \?= (\w+)", text, re.M).group(1)
    commands = _suite_runs(text.replace("$(HYPOTHESIS_PROFILE)", default))
    assert len(commands) >= 3, commands  # test, test-py, test-lowest
    for command in commands:
        match = re.search(r"--hypothesis-profile (\w+)", command)
        assert match, command
        assert settings.get_profile(match.group(1)).deadline is None, command


def test_the_suite_runs_are_found():
    """Guards the two checks above: a command they miss passes vacuously."""
    ci = [c for run in _runs(_workflow("ci.yml")) for c in _suite_runs(run)]
    assert len(ci) >= 2  # the test matrix and min-versions
    assert _suite_runs("uv run --no-sync \\\n  pytest tests/ -p no:cacheprovider")
    assert not _suite_runs("uv run pytest tests/test_plugin.py -p no:cacheprovider")


def test_no_ci_job_or_step_may_fail_without_failing_ci():
    """`continue-on-error` reports a failed leg as a success to `ci-ok`, the
    one required check, so a failure there would block nothing."""
    for name, job in _workflow("ci.yml")["jobs"].items():
        assert "continue-on-error" not in job, name
        for step in job.get("steps", []):
            assert "continue-on-error" not in step, (name, step.get("name"))


def test_the_release_starts_its_notebook_refresh_unconditionally():
    """A release starts notebooks-refresh.yml at its tag. Behind a probe
    (`if gh workflow view ...`), any failure of the probe skipped the refresh
    without notice, and the release shipped stale notebook outputs. Run
    unconditionally, a failed dispatch fails the step (bash runs `-e`)."""
    runs = _runs(_workflow("release-tag.yml"))
    dispatches = [
        line
        for run in runs
        for line in run.splitlines()
        if "gh workflow run notebooks-refresh.yml" in line
    ]
    assert len(dispatches) == 1, runs
    # Not nested in an `if`, a loop or a `||`: at the script's top level.
    assert dispatches[0] == dispatches[0].lstrip(), dispatches
    assert "||" not in dispatches[0] and "&&" not in dispatches[0], dispatches


@cache
def _code_filter() -> list[str]:
    steps = _workflow("ci.yml")["jobs"]["changes"]["steps"]
    (step,) = [s for s in steps if s.get("id") == "filter"]
    return yaml.safe_load(step["with"]["filters"])["code"]


def _is_code(path: str) -> bool:
    return any(fnmatch.fnmatchcase(path, glob) for glob in _code_filter())


def test_what_the_suite_tests_counts_as_code():
    """A PR that changes only these must run the tests of them:
    tests/test_release_script.py loads scripts/release.py (which the release
    workflows run), tests/test_release_metadata.py reads the README's BibTeX
    and CITATION.cff, and tests/test_dependency_floors.py reads the Makefile."""
    scripts = sorted(p.relative_to(ROOT).as_posix() for p in ROOT.glob("scripts/*"))
    assert scripts
    for path in [*scripts, "README.md", "CITATION.cff", "Makefile"]:
        assert _is_code(path), path


def test_the_code_filter_is_read():
    """Guards the check above: the changelog is not code."""
    assert _is_code("src/mushin/workflows.py")
    assert not _is_code("CHANGELOG.md")


def test_every_test_leg_fails_where_pyyaml_lacks_libyaml():
    """Every leg installs PyYAML from a wheel, which bundles libyaml, so a leg
    without it built PyYAML from source and would skip its libyaml tests while
    staying green. The check runs on every leg (no `if:`), before the suite,
    and fails without libyaml; tests/test_no_libyaml.py covers the read
    without it instead."""
    steps = _workflow("ci.yml")["jobs"]["test"]["steps"]
    [check] = [s for s in steps if "__with_libyaml__" in s.get("run", "")]
    assert "if" not in check and "continue-on-error" not in check
    [suite] = [s for s in steps if s.get("name") == "Run tests"]
    assert _suite_runs(suite["run"])
    assert steps.index(check) < steps.index(suite)
    code = re.search(r'python -c "([^"]+)"', check["run"]).group(1)
    hidden = "import sys\nsys.modules['yaml._yaml'] = None\n"
    without = subprocess.run([sys.executable, "-c", hidden + code], check=False)
    assert without.returncode != 0


# --- the shuffled order, and the nightly runs ---------------------------------


def _newest_python() -> str:
    """The newest Python CI's test matrix runs."""
    matrix = _workflow("ci.yml")["jobs"]["test"]["strategy"]["matrix"]
    versions = {*matrix["python-version"]}
    versions |= {leg["python-version"] for leg in matrix["include"]}
    return max(versions, key=lambda v: tuple(int(n) for n in v.split(".")))


def _step(steps: list[dict], **match) -> dict:
    [step] = [s for s in steps if all(s.get(k) == v for k, v in match.items())]
    return step


def _uploads(steps: list[dict], path: str) -> list[dict]:
    return [
        s
        for s in steps
        if s.get("uses", "").startswith("actions/upload-artifact@")
        and s["with"]["path"] == path
    ]


def _pytest_args(command: str) -> str:
    """A command's pytest arguments, from `pytest tests/` to a redirection."""
    return command[command.index("pytest tests/") :].split(" 2>&1")[0].strip()


def _extras(command: str) -> set[str]:
    return set(re.findall(r"--extra (\S+)", command))


def test_one_pr_leg_runs_the_suite_shuffled_with_the_commits_seed():
    """One leg, on Linux and the newest Python, shuffles the tests within
    each module, with a seed taken from the commit under test: a re-run
    replays the order and each commit draws another. The seed is printed.
    Serial (no `-n`), so the seed names the order the tests ran in. Every
    other leg keeps the fixed order (the step runs only on that leg)."""
    job = _workflow("ci.yml")["jobs"]["test"]
    shuffled = [leg for leg in job["strategy"]["matrix"]["include"] if "order" in leg]
    assert shuffled == [
        {"os": "ubuntu-latest", "python-version": _newest_python(), "order": "shuffled"}
    ]
    steps = job["steps"]
    order = _step(steps, id="order")
    suite = _step(steps, name="Run tests")
    assert order["if"] == "matrix.order == 'shuffled'"
    assert steps.index(order) < steps.index(suite)
    assert order["env"]["HEAD_SHA"] == (
        "${{ github.event.pull_request.head.sha || github.sha }}"
    )
    assert suite["run"].endswith(" ${{ steps.order.outputs.args }}")
    assert " -n " not in suite["run"]


@pytest.mark.skipif(sys.platform == "win32", reason="the step runs in Linux's bash")
def test_the_pr_legs_seed_is_its_commits_first_eight_hex_digits(tmp_path):
    """Runs the step's script: it writes the shuffling arguments, with the
    seed, for the suite step, and prints them."""
    order = _step(_workflow("ci.yml")["jobs"]["test"]["steps"], id="order")
    output = tmp_path / "output"
    sha = "0123abcd" + "e" * 32
    env = {**os.environ, "HEAD_SHA": sha, "GITHUB_OUTPUT": str(output)}
    # Actions substitutes its expressions before the shell runs the script.
    script = order["run"].replace("${{ matrix.python-version }}", _newest_python())
    assert "${{" not in script
    done = subprocess.run(
        [shutil.which("bash") or "bash", "-eo", "pipefail", "-c", script],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    args = f"--random-order-bucket=module --random-order-seed={0x0123ABCD}"
    assert output.read_text() == f"args={args}\n"
    assert f"Test order: {args}" in done.stdout
    # The reproduce command in the run's notice is the suite step's command.
    suite = _step(_workflow("ci.yml")["jobs"]["test"]["steps"], name="Run tests")
    [notice] = [line for line in done.stdout.splitlines() if "::notice" in line]
    reproduce = notice.split("To reproduce a failure of this leg: ")[1]
    assert reproduce.startswith("CI=true uv run ")
    assert f" --python {_newest_python()} " in reproduce
    assert _pytest_args(reproduce) == _pytest_args(
        suite["run"].replace("${{ steps.order.outputs.args }}", args)
    )
    assert _extras(reproduce) == _extras(suite["run"])


@cache
def _nightly() -> dict:
    return _workflow("nightly.yml")


def test_the_nightly_workflow_runs_each_night_and_on_demand():
    on = _nightly()[True]  # YAML 1.1 reads the `on` key as a boolean
    [schedule] = on["schedule"]
    assert len(schedule["cron"].split()) == 5
    assert "workflow_dispatch" in on


def test_the_nightly_jobs_write_nothing_but_the_reports_issues():
    assert _nightly()["permissions"] == {"contents": "read"}
    jobs = _nightly()["jobs"]
    assert "permissions" not in jobs["random-order"]
    assert "permissions" not in jobs["properties"]
    assert jobs["report"]["permissions"] == {"issues": "write"}


def test_the_nightly_shuffled_run_draws_a_fresh_seed_and_prints_it():
    """Across modules (`global`), serially (the seed then names the order
    the tests ran in), with a seed drawn each night, not from the commit.
    Its report's reproduce command is the run's own, with that seed."""
    job = _nightly()["jobs"]["random-order"]
    steps = job["steps"]
    order = _step(steps, id="order")
    assert "secrets.randbelow" in order["run"]
    assert "--random-order-bucket=global --random-order-seed=$seed" in order["run"]
    assert 'echo "Test order: $args"' in order["run"]
    [suite] = _suite_runs(_step(steps, id="tests")["run"])
    assert "${{ steps.order.outputs.args }}" in suite
    assert " -n " not in suite
    assert "--hypothesis-profile fast" in suite
    assert "--check-allowances" in suite  # the whole suite runs here
    report = _step(steps, name="Write the failure report")
    assert report["if"] == "failure()"
    assert report["env"]["KIND"] == "random-order"
    reproduce = report["env"]["REPRODUCE"]
    assert reproduce.startswith("CI=true uv run ")
    assert _pytest_args(reproduce) == _pytest_args(suite)
    sync = _step(steps, name="Sync environment (Python 3.15)")
    assert _extras(reproduce) == _extras(sync["run"])
    assert "3.15" == _newest_python()


def test_the_nightly_property_run():
    """The fixed order, on every core, under the `nightly` profile, on the
    oldest and newest Python and on Windows, within four hours; the suite
    step's own timeout ends it in time for the report and the database."""
    job = _nightly()["jobs"]["properties"]
    assert job["timeout-minutes"] == 240
    legs = {
        (leg["os"], leg["python-version"])
        for leg in job["strategy"]["matrix"]["include"]
    }
    newest = _newest_python()
    assert legs == {
        ("ubuntu-latest", "3.11"),
        ("ubuntu-latest", newest),
        ("windows-latest", newest),
    }
    tests = _step(job["steps"], id="tests")
    [suite] = _suite_runs(tests["run"])
    assert "--hypothesis-profile nightly" in suite and " -n auto" in suite
    # The slowest single property bounds the run: its time is printed.
    assert "--durations=25" in suite
    assert "random-order" not in suite
    # A run-wide seed would turn the example database off.
    assert "--hypothesis-seed" not in suite
    assert tests["shell"] == "bash" and suite.endswith("| tee pytest.log")
    assert tests["timeout-minutes"] < job["timeout-minutes"]
    report = _step(job["steps"], name="Write the failure report")
    assert report["if"] == "failure()"
    assert report["env"]["KIND"] == "properties"
    assert _pytest_args(report["env"]["REPRODUCE"]) == _pytest_args(suite)


def test_the_nightly_profile():
    """Many examples, no deadline, a fresh draw, the blob printed, and a
    database, under CI too: there Hypothesis loads its built-in `ci`
    profile, which derandomizes and has no database, and a profile
    registered without a parent would inherit both."""
    from hypothesis.database import DirectoryBasedExampleDatabase

    nightly = settings.get_profile("nightly")
    assert nightly.max_examples == 1000
    assert nightly.deadline is None
    assert nightly.derandomize is False
    assert nightly.print_blob is True
    assert isinstance(nightly.database, DirectoryBasedExampleDatabase)


def test_the_nightly_property_run_keeps_its_example_database():
    """Restored from the newest earlier night of the same job, OS and
    Python, saved after the tests even when they fail (actions/cache's own
    post step saves only on success), and uploaded with a failure."""
    steps = _nightly()["jobs"]["properties"]["steps"]
    restore = _step(steps, uses="actions/cache/restore@v6")
    save = _step(steps, uses="actions/cache/save@v6")
    tests = _step(steps, id="tests")
    assert steps.index(restore) < steps.index(tests) < steps.index(save)
    assert save["if"] == "${{ !cancelled() }}"
    key = restore["with"]["key"]
    assert save["with"]["key"] == key
    for part in ("github.job", "runner.os", "matrix.python-version", "github.run_id"):
        assert "${{ " + part + " }}" in key, part
    prefix = restore["with"]["restore-keys"].strip()
    assert key.startswith(prefix) and "run_id" not in prefix
    assert restore["with"]["path"] == save["with"]["path"] == ".hypothesis/examples"
    [upload] = _uploads(steps, ".hypothesis/examples")
    assert upload["if"] == "failure()" and upload["with"]["include-hidden-files"]
    report = _step(steps, name="Write the failure report")
    assert report["env"]["DATABASE"] == upload["with"]["name"]


def test_the_nightly_report_files_one_issue_per_kind():
    """After both jobs, when one failed: an issue per kind under its own
    label, from the reports the failing legs upload."""
    jobs = _nightly()["jobs"]
    report = jobs["report"]
    assert set(report["needs"]) == {"random-order", "properties"}
    assert report["if"] == "${{ !cancelled() && contains(needs.*.result, 'failure') }}"
    download = _step(report["steps"], uses="actions/download-artifact@v8")
    assert download["with"] == {
        "pattern": "nightly-report-*",
        "merge-multiple": True,
        "path": "nightly-report",
    }
    for name in ("random-order", "properties"):
        [upload] = _uploads(jobs[name]["steps"], "nightly-report/")
        assert upload["if"] == "failure()"
        assert upload["with"]["name"].startswith("nightly-report-")
    [issues] = [s for s in report["steps"] if "gh issue" in s.get("run", "")]
    env = issues["env"]
    assert env["RANDOM_ORDER"] == "${{ needs.random-order.result }}"
    assert env["PROPERTIES"] == "${{ needs.properties.result }}"
    assert env["GH_TOKEN"] == "${{ github.token }}"
    assert env["GH_REPO"] == "${{ github.repository }}"
    assert env["RUN_URL"].endswith("/actions/runs/${{ github.run_id }}")
    calls = re.findall(r'^file (\S+) "\$(\w+)" (\S+) \\$', issues["run"], re.M)
    assert calls == [
        ("random-order", "RANDOM_ORDER", "nightly-random-order"),
        ("properties", "PROPERTIES", "nightly-properties"),
    ]
    assert 'nightly-report/"$1"--*.md' in issues["run"]


def _nightly_report():
    spec = importlib.util.spec_from_file_location(
        "nightly_report", ROOT / "scripts" / "nightly_report.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_FAILING_PROPERTY = """
from hypothesis import given, settings, strategies as st


@settings(print_blob=True, database=None, derandomize=True)
@given(st.integers())
def test_small(x):
    assert x < 10


@settings(print_blob=True, database=None, derandomize=True)
@given(st.text())
def test_short(s):
    assert len(s) < 2
"""


@pytest.mark.parametrize("ci", [True, False], ids=["ci", "not-ci"])
def test_the_nightly_report_holds_what_reproduces_each_failure(
    pytester, monkeypatch, ci
):
    """Run on what Hypothesis and pytest print for real (under xdist, as
    the property legs run), the report has the commit, the run, the
    reproduce command, the failing tests, and each `@reproduce_failure`
    line once, with its test. Under CI, pytest 7.4 and later repeat each
    failure's message whole in the short summary, the decorator included
    (the next test pins that case whatever pytest is installed)."""
    for name in ("CI", "BUILD_NUMBER"):  # what pytest reads to tell CI
        monkeypatch.delenv(name, raising=False)
    if ci:
        monkeypatch.setenv("CI", "true")
    pytester.makepyfile(test_props=_FAILING_PROPERTY)
    log = "\n".join(
        pytester.runpytest_subprocess("-p", "no:cacheprovider", "-n", "2").outlines
    )
    nightly_report = _nightly_report()
    text = nightly_report.report(
        log,
        leg="properties (ubuntu-latest, Python 3.11)",
        commit="0123abcd",
        run_url="https://github.invalid/runs/1",
        reproduce="uv run pytest tests/ --hypothesis-profile nightly",
        database="hypothesis-db-Linux-py3.11",
    )
    for part in (
        "0123abcd",
        "https://github.invalid/runs/1",
        "uv run pytest tests/ --hypothesis-profile nightly",
        "`hypothesis-db-Linux-py3.11`",
        "FAILED test_props.py::test_small",
        "FAILED test_props.py::test_short",
    ):
        assert part in text, part
    blobs = nightly_report.reproduce_failures(log)
    assert sorted(b.split(":")[0] for b in blobs) == ["test_short", "test_small"], log
    for blob in blobs:
        assert blob.split(": ", 1)[1].startswith("@reproduce_failure(")
        assert blob in text
    assert "did not finish" not in text and "before the tests ran" not in text


def test_a_decorator_the_summary_repeats_is_named_once_with_its_test():
    log = textwrap.dedent(
        """\
        ________________________________ test_a ________________________________
        E       You can reproduce this test case by temporarily adding @reproduce_failure('6.1', b'AAA=') as a decorator on your test function
        ________________________________ test_b ________________________________
        E       You can reproduce this test case by temporarily adding @reproduce_failure('6.1', b'BBB=') as a decorator on your test function
        =========================== short test summary info ============================
        FAILED t.py::test_a - assert 10 < 10
        You can reproduce this test case by temporarily adding @reproduce_failure('6.1', b'AAA=') as a decorator on your test function
        FAILED t.py::test_b[x] - assert 2 < 2
        You can reproduce this test case by temporarily adding @reproduce_failure('6.1', b'BBB=') as a decorator on your test function
        ========================= 2 failed in 1.00s =========================
        """
    )
    assert _nightly_report().reproduce_failures(log) == [
        "test_a: @reproduce_failure('6.1', b'AAA=')",
        "test_b: @reproduce_failure('6.1', b'BBB=')",
    ]


def test_the_nightly_report_names_the_stale_allowances(pytester):
    """From the leak guard's own output: its stale-allowance section, run for
    real with --check-allowances on an allowance nothing makes."""
    tests = pytester.mkdir("tests")
    (tests / "conftest.py").write_text(
        f"import sys\nsys.path.insert(0, {str(ROOT / 'tests')!r})\n"
        "pytest_plugins = ['_global_state']\n"
        "import _global_state as guard\n"
        "guard.ENVIRON_SET_ALLOWED['MUSHIN_REPORT_STALE'] = guard.Allowed(\n"
        "    'nothing sets it', ('json',)\n"
        ")\n",
        encoding="utf-8",
    )
    (tests / "test_one.py").write_text(
        "import json  # noqa: F401\ndef test_one():\n    pass\n", encoding="utf-8"
    )
    result = pytester.runpytest_subprocess(
        "-p", "no:cacheprovider", "--check-allowances", "tests"
    )
    log = "\n".join(result.outlines)
    stale = _nightly_report().stale_allowances(log)
    assert "os.environ (set where unset): MUSHIN_REPORT_STALE" in stale, log
    text = _nightly_report().report(
        log, leg="l", commit="c", run_url="u", reproduce="r"
    )
    assert "os.environ (set where unset): MUSHIN_REPORT_STALE" in text
    assert "did not finish" not in text


def test_the_nightly_report_says_when_pytest_did_not_finish():
    nightly_report = _nightly_report()
    kwargs = dict(leg="leg", commit="c", run_url="u", reproduce="r")
    unfinished = nightly_report.report("tests/test_a.py ....", **kwargs)
    assert "pytest did not finish" in unfinished
    assert "before the tests ran" in nightly_report.report(None, **kwargs)


def test_the_nightly_report_is_written_where_the_report_job_reads_it(
    tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "pytest.log").write_text("FAILED tests/test_a.py::test_x\n")
    for name, value in {
        "KIND": "properties",
        "LEG": "properties (windows-latest, Python 3.15)",
        "RUN_URL": "u",
        "REPRODUCE": "r",
        "GITHUB_SHA": "c",
    }.items():
        monkeypatch.setenv(name, value)
    monkeypatch.delenv("DATABASE", raising=False)
    _nightly_report().main()
    written = sorted(p.name for p in (tmp_path / "nightly-report").iterdir())
    stem = "properties--properties-windows-latest-Python-3.15"
    assert written == [f"{stem}.log", f"{stem}.md"]
    assert fnmatch.fnmatch(f"{stem}.md", "properties--*.md")
