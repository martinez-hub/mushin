# Copyright 2023, MASSACHUSETTS INSTITUTE OF TECHNOLOGY
# SPDX-License-Identifier: MIT
"""Run a share of the suite, so that CI can split it over machines.

A pytest plugin (tests/conftest.py lists it) that does nothing unless asked:

- ``--shard K/N`` runs the K-th of N shares, which together hold every test
  once. A share is made of whole test files, but for the longest ones, whose
  tests are dealt out in pieces, and it loads only the files it runs: loading
  all of them takes a machine longer than a fifth of the tests it then runs.
- ``--quick`` runs one quick case of each test function that has one: what a
  PR runs on the setups where only the nightly run runs every test.
- ``--store-durations FILE`` writes how long each test took, in the form of
  tests/durations.json, which both of the above read.

Which share a test is in follows from its own name, the test files there are
and tests/durations.json, all the same on every machine of a run, and never
from the other tests a machine collected. So machines cannot disagree on who
runs a test, and a test the durations do not list yet, or list wrongly, is
still run once: only the balance suffers. Refresh that file from the nightly
run now and then (CONTRIBUTING.md says how).
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
DURATIONS = ROOT / "tests" / "durations.json"

_TEST = re.compile(r"^\s*(?:async )?def (test_\w+)", re.MULTILINE)

#: Seconds from which a test is listed on its own; the others of its file, the
#: quick ones, are listed as one total, under the name "".
LISTED = 0.2
#: A file longer than this is dealt out in pieces of about this length.
PIECE = 60.0
#: What a file that has no durations yet is taken to need.
UNKNOWN = 10.0

Durations = dict[str, dict[str, float]]


def split_name(nodeid: str) -> tuple[str, str]:
    """A test's file, and its name within it."""
    file, _, name = nodeid.partition("::")
    return file, name


def function_of(nodeid: str) -> str:
    """A test's name without its parameters."""
    file, name = split_name(nodeid)
    return f"{file}::{name.partition('[')[0]}"


def _dealt(weights: dict, hands: int) -> list[list]:
    """``weights``' keys in ``hands`` lists of about the same total weight:
    each key in turn, heaviest first, to the lightest list so far."""
    dealt: list[list] = [[] for _ in range(hands)]
    totals = [0.0] * hands
    for key in sorted(weights, key=lambda k: (-weights[k], k)):
        lightest = totals.index(min(totals))
        dealt[lightest].append(key)
        totals[lightest] += weights[key]
    return dealt


def plan(files: list[str], durations: Durations, shards: int) -> list[dict]:
    """Who runs what: for each of ``shards`` shares, its files, each with the
    names it runs of it: None for the whole file, and otherwise a set, in
    which "" stands for every test the durations do not list."""
    units: dict[tuple[str, tuple[str, ...]], float] = {}
    for file in files:
        times = durations.get(file) or {"": UNKNOWN}
        total = sum(times.values())
        pieces = math.ceil(total / PIECE)
        if pieces <= 1 or len(times) == 1:
            units[file, ()] = total
            continue
        # "" is dealt with the listed tests, there or not, so that exactly
        # one piece has the tests that are not listed.
        for piece in _dealt({"": 0.0, **times}, min(pieces, len(times))):
            if piece:
                units[file, tuple(piece)] = sum(times.get(n, 0.0) for n in piece)
    shares: list[dict] = []
    for keys in _dealt(units, shards):
        share: dict[str, set[str] | None] = {}
        for file, names in keys:
            if not names:
                share[file] = None
            else:
                share[file] = (share.get(file) or set()) | set(names)
        shares.append(share)
    return shares


def runs(share: dict, nodeid: str, durations: Durations) -> bool:
    """Whether ``share`` (one of `plan`'s) runs the test."""
    file, name = split_name(nodeid)
    if file not in share:
        return False
    names = share[file]
    if names is None:
        return True
    return (name if name in durations.get(file, {}) else "") in names


def quick(nodeids: list[str], durations: Durations) -> set[str]:
    """The first case of each test function that the durations do not list as
    a long one."""
    first: dict[str, str] = {}
    for nodeid in nodeids:
        file, name = split_name(nodeid)
        if name not in durations.get(file, {}):
            first.setdefault(function_of(nodeid), nodeid)
    return set(first.values())


def quick_weights(files: list[str], durations: Durations) -> Durations:
    """What a quick run of each file weighs: its test functions but the long
    ones. `quick` runs one case of each at most, and none takes long."""
    weights: Durations = {}
    for file in files:
        named = set(_TEST.findall((ROOT / file).read_text(encoding="utf-8")))
        weights[file] = {"": float(len(named - set(durations.get(file, {}))))}
    return weights


def test_files() -> list[str]:
    found = (ROOT / "tests").rglob("test_*.py")
    return sorted(path.relative_to(ROOT).as_posix() for path in found)


def read_durations(path: Path = DURATIONS) -> Durations:
    return json.loads(path.read_text(encoding="utf-8"))


def grouped(took: dict[str, float], files: list[str]) -> Durations:
    """Each test's seconds, by its id, as tests/durations.json holds them. One
    of ``files`` that ran no test (those only the docs and SLURM jobs run) is
    listed as taking none, or a share would keep `UNKNOWN` seconds for it."""
    found: Durations = {file: {"": 0.0} for file in files}
    for nodeid, seconds in sorted(took.items()):
        file, name = split_name(nodeid)
        times = found.setdefault(file, {"": 0.0})
        if seconds >= LISTED:
            times[name] = round(seconds, 1)
        else:
            times[""] += seconds
    for times in found.values():
        times[""] = round(times[""], 1)
    return dict(sorted(found.items()))


def _shard(text: str) -> tuple[int, int]:
    """``K/N`` as ``(K, N)``."""
    try:
        shard, shards = (int(part) for part in text.split("/"))
    except ValueError:
        raise pytest.UsageError(f"--shard takes K/N, as 3/12, not {text!r}") from None
    if not 1 <= shard <= shards:
        raise pytest.UsageError(f"--shard {text}: there is no such share")
    return shard, shards


class _Share:
    """Collects and runs only this run's share of the suite."""

    def __init__(self, config):
        self.durations = read_durations()
        self.quick = config.getoption("--quick")
        self.share = None
        if config.getoption("--shard"):
            shard, shards = _shard(config.getoption("--shard"))
            times = self.durations
            if self.quick:
                times = quick_weights(test_files(), times)
            self.share = plan(test_files(), times, shards)[shard - 1]

    def pytest_ignore_collect(self, collection_path):
        if self.share is None or collection_path.suffix != ".py":
            return None
        if not collection_path.name.startswith("test_"):
            return None
        try:
            file = collection_path.relative_to(ROOT).as_posix()
        except ValueError:
            return None
        return True if file not in self.share else None

    @pytest.hookimpl(trylast=True)
    def pytest_collection_modifyitems(self, config, items):
        chosen = [item.nodeid for item in items]
        if self.share is not None:
            chosen = [i for i in chosen if runs(self.share, i, self.durations)]
        if self.quick:
            chosen = quick(chosen, self.durations)
        chosen = set(chosen)
        dropped = [item for item in items if item.nodeid not in chosen]
        kept = [item for item in items if item.nodeid in chosen]

        def took(item) -> float:
            file, name = split_name(item.nodeid)
            return self.durations.get(file, {}).get(name, 0.0)

        # The longest first, so that no worker starts one as the others end
        # (with pytest-xdist's `--maxschedchunk 1`, which hands the tests out
        # one by one: by default a worker gets several in a row at once).
        kept.sort(key=took, reverse=True)
        if dropped:
            config.hook.pytest_deselected(items=dropped)
        items[:] = kept


class _Stopwatch:
    """Writes how long each test took, once the run has ended."""

    def __init__(self, path: str):
        self.path = Path(path)
        self.took: dict[str, float] = {}

    def pytest_runtest_logreport(self, report):
        self.took[report.nodeid] = self.took.get(report.nodeid, 0) + report.duration

    def pytest_sessionfinish(self):
        found = grouped(self.took, test_files())
        text = json.dumps(found, indent=0, ensure_ascii=False)
        self.path.write_text(text + "\n", encoding="utf-8")


def pytest_addoption(parser):
    group = parser.getgroup("shards", "run a share of the suite (tests/_shards.py)")
    group.addoption("--shard", metavar="K/N", help="run the K-th of N shares")
    group.addoption(
        "--quick", action="store_true", help="run a quick case of each test function"
    )
    group.addoption(
        "--store-durations", metavar="FILE", help="write how long each test took"
    )


def pytest_configure(config):
    if config.getoption("--shard") or config.getoption("--quick"):
        config.pluginmanager.register(_Share(config), "mushin-share")
    path = config.getoption("--store-durations")
    # Under pytest-xdist the controller sees every worker's reports.
    if path and not hasattr(config, "workerinput"):
        config.pluginmanager.register(_Stopwatch(path), "mushin-stopwatch")
