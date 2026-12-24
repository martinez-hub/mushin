# Copyright 2023, MASSACHUSETTS INSTITUTE OF TECHNOLOGY
# SPDX-License-Identifier: MIT
"""CI splits the suite over machines (tests/_shards.py): every test must run
on exactly one of them, whatever tests/durations.json says of it."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from hypothesis import given
from hypothesis import strategies as st

import _shards

ROOT = Path(__file__).resolve().parents[1]

_seconds = st.floats(0, 200, allow_nan=False)
_file = st.sampled_from([f"tests/test_{c}.py" for c in "abcdefgh"])
_name = st.sampled_from(["", *(f"test_{n}" for n in range(6)), "test_0[a/b::c]"])
_durations = st.dictionaries(_file, st.dictionaries(_name, _seconds, max_size=8))


@given(
    files=st.sets(_file, min_size=1),
    durations=_durations,
    shards=st.integers(1, 9),
    names=st.sets(st.tuples(_file, _name.filter(bool)), max_size=20),
)
def test_every_test_is_in_one_share(files, durations, shards, names):
    """Listed or not, in a listed file or not, and whichever tests the
    durations still list that are gone."""
    shares = _shards.plan(sorted(files), durations, shards)
    assert len(shares) == shards
    for file, name in names:
        if file not in files:
            continue
        nodeid = f"{file}::{name}"
        running = [s for s in shares if _shards.runs(s, nodeid, durations)]
        assert len(running) == 1, nodeid


def test_the_shares_take_about_as_long():
    """Of the suite as it is, split as CI splits it: the longest share is what
    a PR waits for. A test longer than a share would be this too."""
    durations = _shards.read_durations()
    files = _shards.test_files()

    def seconds(share: dict) -> float:
        total = 0.0
        for file, names in share.items():
            times = durations.get(file) or {"": _shards.UNKNOWN}
            chosen = times if names is None else names
            total += sum(times.get(name, 0.0) for name in chosen)
        return total

    took = [seconds(share) for share in _shards.plan(files, durations, 10)]
    assert max(took) < 1.1 * sum(took) / len(took)


def test_the_shares_of_a_quick_run_hold_about_as_many_tests():
    """A file's quick run takes as long as it has tests, however long its
    whole run takes: weighed by that, one of three shares had 314 tests and
    another 1,066."""
    files = _shards.test_files()
    this = "tests/test_shards.py"
    long = {this: {"test_the_shares_take_about_as_long": 9.0}}
    counted = _shards.quick_weights([this], {})[this][""]
    assert _shards.quick_weights([this], long)[this][""] == counted - 1
    weights = _shards.quick_weights(files, _shards.read_durations())
    held = [sum(weights[f][""] for f in s) for s in _shards.plan(files, weights, 3)]
    assert max(held) < 1.1 * sum(held) / len(held)


def test_a_quick_run_keeps_one_quick_case_of_each_function():
    file = "tests/test_a.py"
    durations = {
        file: {"": 1.0, "test_x[1]": 9.0, "test_y": 5.0, "test_z[1]": 0.7}
        | {"test_z[2]": 0.5}
    }
    names = ["test_x[1]", "test_x[2]", "test_x[3]", "test_y", "test_z[1]", "test_z[2]"]
    kept = _shards.quick([f"{file}::{n}" for n in [*names, "test_new"]], durations)
    assert kept == {f"{file}::{n}" for n in ("test_x[2]", "test_new")}


def test_the_durations_hold_every_tests_time():
    took = {
        "tests/test_a.py::test_x[a::b]": 2.04,
        "tests/test_a.py::test_y": 0.2,
        "tests/test_a.py::test_z": 0.3,
        "tests/test_b.py::T::test_w": 0.1,
    }
    grouped = _shards.grouped(took, ["tests/test_a.py", "tests/test_only_slurm.py"])
    assert grouped == {
        "tests/test_a.py": {"": 0.5, "test_x[a::b]": 2.0},
        "tests/test_b.py": {"": 0.1},
        "tests/test_only_slurm.py": {"": 0.0},
    }


@pytest.mark.parametrize("shard", ["3", "0/2", "3/2", "a/b", "1/2/3"])
def test_a_share_there_is_not_is_refused(shard):
    with pytest.raises(pytest.UsageError, match="--shard"):
        _shards._shard(shard)


_FILES = ["tests/test_conftest.py", "tests/test_agents_md.py", "tests/test_shards.py"]
_TIMED = "tests/test_shards.py::test_the_durations_hold_every_tests_time"

#: Runs pytest over `_FILES` once for each set of options, all in one process,
#: which imports what tests/conftest.py needs once. Prints what each collected.
_RUNS = """
import json, sys
import pytest

class Collected:
    def pytest_collection_finish(self, session):
        self.ids = [item.nodeid for item in session.items]

def collected(*args):
    plugin = Collected()
    plugin.ids = []
    code = pytest.main([*args, "-q", "-p", "no:cacheprovider"], plugins=[plugin])
    # 5: no test collected, which a share of three files may well be.
    assert code in (0, 5), code
    return plugin.ids

files, timed, out = json.loads(sys.argv[1])
found = {
    " ".join(options): collected(*files, "--collect-only", *options)
    for options in ([], ["--shard", "1/2"], ["--shard", "2/2"], ["--quick"])
}
collected(timed, "--store-durations", out)
print("\\n" + json.dumps(found))
"""


def test_the_options_run_a_share_and_store_the_durations(tmp_path):
    out = tmp_path / "durations.json"
    done = subprocess.run(
        [sys.executable, "-c", _RUNS, json.dumps([_FILES, _TIMED, str(out)])],
        cwd=ROOT,
        env={**os.environ, "PYTHONPATH": str(ROOT / "src")},
        capture_output=True,
        text=True,
        check=False,
    )
    assert done.returncode == 0, done.stdout + done.stderr
    found = json.loads(done.stdout.splitlines()[-1])
    whole = found[""]
    assert {_shards.split_name(nodeid)[0] for nodeid in whole} == set(_FILES)
    assert sorted(found["--shard 1/2"] + found["--shard 2/2"]) == sorted(whole)
    functions = {_shards.function_of(nodeid) for nodeid in whole}
    quick = found["--quick"]
    assert quick and len(quick) < len(whole)
    assert len({_shards.function_of(nodeid) for nodeid in quick}) == len(quick)
    assert {_shards.function_of(nodeid) for nodeid in quick} <= functions
    assert list(json.loads(out.read_text("utf-8"))) == _shards.test_files()
