# Copyright 2023, MASSACHUSETTS INSTITUTE OF TECHNOLOGY
# SPDX-License-Identifier: MIT
"""The completed cells a resume sets aside before it launches, and the map
of prior cells it reads them by.

A resume reads each completed cell it reuses from an entry of its own under
``<working_dir>/.mushin/displaced/``, set aside before any job runs, so no
job reads a reused result from a dir another job of the resume writes (the
sweep-level properties are in ``test_regressions_resume_io_reload.py``).
Here: what an entry holds, that the map a resume builds never names a dir
holding another cell's record for a cell, what a resume does when an entry
cannot be made, and that no reader of a sweep's cell dirs takes an entry
for a cell."""

from __future__ import annotations

import json
import os
import re
import tempfile
import warnings
from pathlib import Path

import pytest
from hypothesis import HealthCheck, example, given, settings
from hypothesis import strategies as st

import mushin
from mushin import _jobs, _sweep_io, export, multirun
from mushin._resume import STATUS_FILE, read_cell_status, write_cell_status
from mushin._sweep_io import (
    MANIFEST_FILE,
    METRICS_FILE,
    PROVENANCE_FILE,
    Manifest,
    combo_key,
    displaced_records,
    set_aside,
    write_metrics_sidecar,
)
from mushin.workflows import MultiRunMetricsWorkflow, _PriorCells

_SETTINGS = settings(
    deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture]
)


def _fresh(tmp_path) -> Path:
    return Path(tempfile.mkdtemp(dir=tmp_path))


def _record(d: Path, x, config_hash) -> None:
    """Write cell ``x``'s completed record into ``d``, fingerprinted with
    ``config_hash``; ``"legacy"`` writes one from before fingerprints, which
    had no ``format`` either (0.22.0), and ``None`` one whose run had no
    config fingerprint, which matches no later run's."""
    write_cell_status(
        d,
        status="completed",
        combo={"x": x},
        attempt=1,
        config_hash=None if config_hash == "legacy" else config_hash,
    )
    if config_hash == "legacy":
        data = json.loads((d / STATUS_FILE).read_text())
        del data["format"]
        (d / STATUS_FILE).write_text(json.dumps(data))


def _cell(root: Path, name: str, x, status="completed", value=None) -> Path:
    d = root / name
    d.mkdir(parents=True, exist_ok=True)
    digest = None
    if value is not None:
        digest = write_metrics_sidecar(d, {"v": value})
    write_cell_status(d, status=status, combo={"x": x}, attempt=1, metrics=digest)
    return d


# --------------------------------------------------------------------------
# The prior map: a seeded entry whose dir holds another cell's record (N11).


@_SETTINGS
@given(
    seeded=st.dictionaries(st.integers(0, 3), st.sampled_from("0123"), max_size=4),
    records=st.dictionaries(
        st.sampled_from("0123"),
        st.tuples(st.integers(0, 3), st.sampled_from(["completed", "failed"])),
        max_size=4,
    ),
)
@example(seeded={1: "0"}, records={"0": (3, "completed")})  # the reported case
@example(seeded={1: "0"}, records={})  # a sweep from before records
def test_the_prior_map_never_names_a_dir_holding_another_cells_record(
    tmp_path, seeded, records
):
    """Whatever an earlier run's manifest names (each cell's dir, completed)
    and whatever records the dirs hold now, the map a resume builds gives
    each cell a dir that holds that cell's record, or no record at all (a
    sweep from before records, whose manifest alone says so); the records
    themselves always count.

    Regression: unreleased: a run that raised, or was killed, saves no
    manifest, and the earlier one named a dir that run had given another
    cell, which a resume then read as this cell's."""
    root = _fresh(tmp_path)
    for name, (x, status) in records.items():
        _cell(root, name, x, status)
    cells = {
        combo_key({"x": x}): {"dir": d, "status": "completed"}
        for x, d in seeded.items()
    }
    (root / MANIFEST_FILE).write_text(
        json.dumps({"schema": 1, "params": ["x"], "cells": cells})
    )
    m = Manifest.from_cell_status(root, ["x"])
    for name, (x, status) in records.items():
        key = combo_key({"x": x})
        assert key in m.cells
    for key, entry in m.cells.items():
        held = records.get(entry["dir"])
        assert held is None or combo_key({"x": held[0]}) == key, (key, entry)


# --------------------------------------------------------------------------
# An entry.


@pytest.mark.parametrize("links", [True, False], ids=["hard-link", "copy"])
def test_an_entry_keeps_the_cell_as_it_was_set_aside(tmp_path, monkeypatch, links):
    """An entry holds the cell's record, metrics and provenance record as
    they were when it was set aside, whether the filesystem links or copies
    them, however the dir is rewritten after (a record replaced, a metrics
    file removed, as the job that takes the dir does); the dir keeps its
    files."""
    if not links:

        def no_link(*args, **kwargs):
            raise OSError("this filesystem does not link")

        monkeypatch.setattr(os, "link", no_link)
    root = _fresh(tmp_path)
    d = _cell(root, "0", 1, value=1.5)
    (d / PROVENANCE_FILE).write_text('{"cell": 1}')
    key = combo_key({"x": 1})
    where = set_aside(root, key, "0")
    assert _sweep_io.is_displaced(where)
    assert (d / STATUS_FILE).exists() and (d / METRICS_FILE).exists()
    assert (d / PROVENANCE_FILE).exists()
    write_cell_status(d, status="running", combo={"x": 2}, attempt=1)
    (d / METRICS_FILE).unlink()
    # As the job that takes the dir writes its own record (write_provenance).
    _sweep_io._atomic_write_text(d / PROVENANCE_FILE, '{"cell": 2}', mkdir=False)
    entry = root / where
    assert json.loads((entry / METRICS_FILE).read_text()) == {"v": 1.5}
    assert (entry / PROVENANCE_FILE).read_text() == '{"cell": 1}'
    assert json.loads((entry / STATUS_FILE).read_text())["combo"] == {"x": 1}
    assert displaced_records(root) == {key: [where]}
    # Set aside again (a later resume) while the dir holds the same files:
    # the same entry, not a second.
    d1 = _cell(root, "1", 1, value=1.5)
    once = set_aside(root, key, "1")
    assert set_aside(root, key, "1") == once
    assert len(list(entry.parent.iterdir())) == 2
    # Once the dir holds another record of the cell, a new entry, beside
    # the one before, which it never replaces: that may be the only copy of
    # an earlier result (another config's, which a later resume may match).
    write_metrics_sidecar(d1, {"v": 2.5})
    write_cell_status(d1, status="completed", combo={"x": 1}, attempt=1)
    again = set_aside(root, key, "1")
    assert again != once
    assert json.loads((root / again / METRICS_FILE).read_text()) == {"v": 2.5}
    assert json.loads((root / once / METRICS_FILE).read_text()) == {"v": 1.5}
    assert sorted(displaced_records(root)[key]) == sorted([where, once, again])
    # An entry without a provenance record (as one set aside by a mushin from
    # before entries took it) is not the same as the dir that holds one.
    (d1 / PROVENANCE_FILE).write_text('{"cell": 1}')
    latest = set_aside(root, key, "1")
    assert latest not in (once, again)
    assert (root / latest / PROVENANCE_FILE).read_text() == '{"cell": 1}'
    assert set_aside(root, key, "1") == latest


def test_only_complete_entries_of_completed_cells_are_read(tmp_path):
    """An entry is read only whole (not one a kill left half made, under
    its temporary name) and only for a cell that completed."""
    root = _fresh(tmp_path)
    store = root.joinpath(*_sweep_io.DISPLACED_DIR)
    _cell(store, "abc.123.tmp", 1)
    _cell(store, "failed", 2, status="failed")
    store.joinpath("empty").mkdir()
    _cell(store, "done", 3)
    assert displaced_records(root) == {
        combo_key({"x": 3}): [Path(*_sweep_io.DISPLACED_DIR, "done").as_posix()]
    }


def test_a_cell_that_cannot_be_set_aside_runs_again_with_a_warning(
    tmp_path, monkeypatch
):
    """A completed cell whose entry cannot be made is not reused (a job
    taking its dir could rewrite it before its own job reads it): it runs,
    and a warning says why."""
    root = _fresh(tmp_path)
    _cell(root, "0", 1, value=1.5)
    _cell(root, "1", 2, value=2.5)
    real = _sweep_io.set_aside

    def fail_for_one(root_, key, where):
        if key == combo_key({"x": 1}):
            raise OSError("no space left on device")
        return real(root_, key, where)

    monkeypatch.setattr(_sweep_io, "set_aside", fail_for_one)
    with pytest.warns(UserWarning, match="could not be set aside"):
        prior = _PriorCells.for_resume(root, ["x"])
    assert set(prior.completed) == {combo_key({"x": 2})}
    assert _sweep_io.is_displaced(prior.completed[combo_key({"x": 2})])


# --------------------------------------------------------------------------
# No reader of a sweep's cells takes an entry for a cell.


class _W(MultiRunMetricsWorkflow):
    @staticmethod
    def task(x):
        return dict(v=x + 0.5)


def _views(root: Path) -> dict:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return {
            "show": [(r["x"], r["status"], r.get("v")) for r in mushin.show(root).rows],
            "export": export.table(root),
            "diff": [r["x"] for r in mushin.diff(root, root).rows],
            "best": mushin.best(root, "v").value,
            "reload": _W()
            .load_from_dir(root, METRICS_FILE)
            .to_xarray()["v"]
            .values.tolist(),
            "experiments": sorted(e.working_dir for e in mushin.load_experiment(root)),
            "progress": str(mushin.show(root).progress),
            "ends": sorted(map(repr, _jobs._recorded_ends(root))),
            "collect": _raised(mushin.collect, root),
        }


def _raised(fn, *args):
    """What ``fn`` raises (its type and text), or None."""
    try:
        fn(*args)
    except Exception as error:  # noqa: BLE001 - what is raised is compared
        return f"{type(error).__name__}: {error}"
    return None


def test_no_reader_of_a_sweep_takes_a_set_aside_entry_for_a_cell(tmp_path):
    """Every reader of a sweep dir's cells (`show` and its progress, `best`,
    `diff`, the export, a reload, the experiments, the records of job ends,
    `collect`) reads the same whether or not a resume left entries set aside in it (one that raised, or was killed):
    an entry, two levels down with no `.hydra`, is not a cell."""
    root = tmp_path / "s"
    _W().run(x=multirun([1, 2]), working_dir=str(root))
    before = _views(root)
    set_aside(root, combo_key({"x": 1}), "0")
    set_aside(root, combo_key({"x": 7}), "1")  # another sweep's cell
    assert (root / ".mushin").exists()
    assert _views(root) == before


# --------------------------------------------------------------------------
# The reuse itself: only the cell's own record (N11, at its seam).


def _runner(prior: _PriorCells):
    """The task runner as `_settle` reads it, resuming ``prior``."""
    from mushin.workflows import _TaskRunner

    runner = object.__new__(_TaskRunner)
    runner.sampled_indices, runner.prior_manifest = None, prior
    runner.swept_names, runner.code_hash = ("x",), None
    runner.code_roots, runner.code_body_roots = (), ()
    runner._code_token, runner.script_entries = "t", {}
    runner.cache_dir, runner.cache_ok = None, True
    return runner


@_SETTINGS
@given(
    recorded=st.one_of(st.none(), st.integers(0, 3), st.just("unreadable")),
    fingerprint=st.sampled_from(["c", "legacy", None]),
)
@example(recorded=3, fingerprint="legacy")  # the reported case
@example(recorded=1, fingerprint=None)
def test_a_resume_reuses_a_cell_only_from_its_own_record(
    tmp_path, recorded, fingerprint
):
    """Whatever record the dir the prior map names for cell x=1 holds
    (another cell's, x=1's own, an unreadable one, or none, as in a sweep
    from before records, whose manifest alone said it completed), the cell
    is reused exactly when it is x=1's own or there is none, its own with a
    matching fingerprint or from before fingerprints, so none to compare;
    its own from a run that had no config fingerprint is not reused, since
    nothing says that run's config was this one's."""
    from omegaconf import OmegaConf

    from mushin.workflows import _COMPUTE

    root = _fresh(tmp_path)
    d = root / "0"
    d.mkdir()
    write_metrics_sidecar(d, {"v": 9.0})
    if recorded == "unreadable":
        (d / STATUS_FILE).write_text("{ cut short")
    elif recorded is not None:
        _record(d, recorded, fingerprint)
    key = combo_key({"x": 1})
    runner = _runner(_PriorCells(str(root), ("x",), {key: "0"}))
    cwd = root / "new"
    cwd.mkdir()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        value, _, record = runner._settle(
            OmegaConf.create({"x": 1}), cwd, {"x": 1}, "c", 0, write_cell_status
        )
    if recorded is None or (recorded == 1 and fingerprint is not None):
        assert value == {"v": 9.0} and record is not None
    else:
        assert value is _COMPUTE and record is None
    # A cell not reused for its run's want of a fingerprint says so.
    said = [str(w.message) for w in caught]
    if recorded == 1 and fingerprint is None:
        assert any("had no fingerprint of its config" in m for m in said), said


def test_a_cell_from_before_records_set_aside_is_found_again(tmp_path):
    """A cell of a sweep from before records (its manifest alone says it
    completed, and its dir holds only its metrics) is found again in its
    entry by a later resume, as a kill may leave it: the entry names its
    key."""
    root = _fresh(tmp_path)
    d = root / "0"
    d.mkdir()
    write_metrics_sidecar(d, {"v": 1.5})
    key = combo_key({"x": 1})
    where = set_aside(root, key, "0")
    assert displaced_records(root) == {key: [where]}


# --------------------------------------------------------------------------
# An entry stays as it was set aside: every writer of a cell's record and
# metrics file replaces it (a new file renamed over it) or unlinks it, and
# none writes into it, so the hard link an entry holds keeps the old bytes.


def test_rewriting_a_cell_dir_leaves_its_entry_as_it_was(tmp_path):
    """Whatever writes a cell's dir after its cell was set aside (its record
    and metrics written again, removed, the whole cell run again by another
    sweep), the entry's bytes do not change."""
    root = tmp_path / "s"
    _W().run(x=multirun([1, 2]), working_dir=str(root))
    key = combo_key({"x": 1})
    entry = root / set_aside(root, key, "0")
    before = {f.name: f.read_bytes() for f in entry.iterdir()}
    d = root / "0"
    write_cell_status(d, status="running", combo={"x": 5}, attempt=1)
    write_metrics_sidecar(d, {"v": -1.0})
    _sweep_io.remove_sidecar(d / METRICS_FILE)
    write_metrics_sidecar(d, {"v": -2.0})
    # A later sweep runs another cell in dir 0, and raises before it saves
    # its manifest (which would remove the entries).
    with warnings.catch_warnings(), pytest.raises(RuntimeError):
        warnings.simplefilter("ignore")
        _Raises().run(x=multirun([5, 6]), working_dir=str(root))
    assert read_cell_status(d)["combo"] == {"x": 5}
    assert {f.name: f.read_bytes() for f in entry.iterdir()} == before


class _Raises(MultiRunMetricsWorkflow):
    @staticmethod
    def task(x):
        if x == 6:
            raise RuntimeError("stops the sweep before its manifest")
        return dict(v=x + 0.5)


_IN_PLACE = re.compile(
    r"(STATUS_FILE|METRICS_FILE|mushin_cell_status\.json|mushin_metrics\.json)"
    r".*\.(write_text|write_bytes|open)\(|open\([^)]*(STATUS_FILE|METRICS_FILE)"
)


def test_no_writer_in_src_writes_a_record_or_metrics_file_in_place():
    """The rule the entries rely on, read off the source: no line of
    `src/` opens or writes a cell's record or metrics file in place (they
    are written by `_sweep_io._atomic_write_json`, which renames a new file
    over the old)."""
    src = Path(__file__).resolve().parents[1] / "src"
    found = [
        f"{path.relative_to(src)}:{n}: {line.strip()}"
        for path in sorted(src.rglob("*.py"))
        for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1)
        if _IN_PLACE.search(line)
    ]
    assert found == []


# --------------------------------------------------------------------------
# A cell recorded completed more than once: every record is a candidate,
# newest first, whatever order the filesystem lists the dirs in.


def _listing(monkeypatch, root: Path, order):
    """List ``root``'s children in ``order`` (a permutation of indices)."""
    real = Path.iterdir

    def iterdir(self):
        children = list(real(self))
        if self == root:
            children = sorted(children)
            return iter([children[i] for i in order(len(children))])
        return iter(children)

    monkeypatch.setattr(Path, "iterdir", iterdir)


_RECORDS = st.lists(
    st.tuples(
        st.integers(0, 2),  # the cell (x)
        st.sampled_from(["completed", "completed", "failed"]),
        st.integers(0, 2),  # its time, in seconds: ties included
    ),
    min_size=1,
    max_size=6,
)


@_SETTINGS
@given(records=_RECORDS, shuffle=st.randoms(use_true_random=False))
@example(
    records=[(2, "completed", 0), (2, "completed", 0), (2, "completed", 1)],
    shuffle=__import__("random").Random(1),
)
def test_a_cells_records_are_ordered_whatever_the_listing_order(
    tmp_path, monkeypatch, records, shuffle
):
    """Whatever records the dirs hold (one cell's in several, failed ones
    among them, written in one clock tick or not), the prior cells a resume
    builds are the same however the filesystem lists the dirs: each cell's
    completed records, newest first, ties by dir number."""
    import os

    root = _fresh(tmp_path)
    for i, (x, status, t) in enumerate(records):
        d = _cell(root, str(i), x, status, value=float(i))
        stamp = 1_700_000_000_000_000_000 + t * 10**9
        os.utime(d / STATUS_FILE, ns=(stamp, stamp))

    def build(order):
        with monkeypatch.context() as patch:
            _listing(patch, root, order)
            prior = _PriorCells.from_manifest(Manifest.from_cell_status(root, ["x"]))
        return {k: prior.candidates(k) for k in prior.completed}

    listed = build(lambda n: list(range(n)))
    assert build(lambda n: list(reversed(range(n)))) == listed
    assert build(lambda n: shuffle.sample(range(n), n)) == listed
    for x in {x for x, _, _ in records}:
        own = [
            (-t, i)
            for i, (x_, status, t) in enumerate(records)
            if x_ == x and status == "completed"
        ]
        want = tuple(str(i) for _, i in sorted(own))
        assert listed.get(combo_key({"x": x}), ()) == want


_CALLS: list = []


class _ByLr(MultiRunMetricsWorkflow):
    @staticmethod
    def task(x, lr):
        _CALLS.append((x, lr))
        return dict(v=float(lr) + x / 100)


@_SETTINGS
@given(
    first=st.sampled_from([0.1, 0.2]),
    second=st.sampled_from([0.1, 0.2, 0.3]),
    resumed=st.sampled_from([0.1, 0.2, 0.3]),
    reverse=st.booleans(),
)
@example(first=0.1, second=0.2, resumed=0.1, reverse=False)  # the older matches
@example(first=0.1, second=0.2, resumed=0.2, reverse=True)  # the newer matches
def test_a_resume_reuses_the_record_that_matches_whatever_the_listing_order(
    tmp_path, monkeypatch, first, second, resumed, reverse
):
    """A cell a working_dir holds completed twice (an earlier sweep left it
    in dir 1; a later fresh sweep put it in dir 0 under another lr) is
    reused, on a resume, from the record computed under the resume's lr,
    the older one too when the newer does not match, and is run again only
    when neither does; and that outcome is the same whichever order the
    filesystem lists the dirs in.

    Regression: unreleased (found by the stream's review): the resume took
    whichever record the listing gave last, so it re-ran the cell with a
    false "completed under a different config" warning, or reused it,
    depending on the order of the dirs."""
    wd = _fresh(tmp_path)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _ByLr().run(x=multirun([1, 2]), lr=first, working_dir=str(wd))
        _ByLr().run(x=multirun([2]), lr=second, working_dir=str(wd))
    _CALLS.clear()
    wf = _ByLr()
    with monkeypatch.context() as patch:
        _listing(
            patch, wd, lambda n: list(reversed(range(n))) if reverse else list(range(n))
        )
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            wf.run(x=multirun([2]), lr=resumed, working_dir=str(wd), resume=True)
    matched = resumed in (first, second)
    assert _CALLS == ([] if matched else [(2, resumed)])
    assert wf.to_xarray()["v"].values.tolist() == [resumed + 0.02]
    warned = [w for w in caught if "different config" in str(w.message)]
    assert bool(warned) == (not matched)


# --------------------------------------------------------------------------
# At the seam: which candidate `_settle` reuses (N11, and #359's dir that
# cannot be resolved).


_KINDS = st.sampled_from(
    [
        "own",
        "own-legacy",
        "own-unfingerprinted",
        "other-cell",
        "unreadable",
        "no-record",
        "unresolvable",
    ]
)


@_SETTINGS
@given(
    candidates=st.lists(
        st.tuples(_KINDS, st.sampled_from(["c", "d"])), min_size=1, max_size=4
    )
)
@example(candidates=[("other-cell", "c")])  # the reported N11 case
@example(candidates=[("own", "d"), ("own", "c")])  # the older one matches
@example(candidates=[("own-legacy", "c"), ("own", "c")])  # matching beats legacy
@example(candidates=[("own", "d"), ("own-legacy", "c")])  # R06: no legacy then
@example(candidates=[("unresolvable", "c"), ("own", "c")])
@example(candidates=[("own-unfingerprinted", "c")])
@example(candidates=[("own-unfingerprinted", "c"), ("own-legacy", "c")])
@example(candidates=[("own-unfingerprinted", "c"), ("own", "c")])
def test_a_resume_reuses_a_cell_only_from_its_own_matching_record(tmp_path, candidates):
    """Whatever records a cell's candidates (newest first) hold, another
    cell's, an unreadable one, none (a sweep from before records), a dir
    that cannot be resolved (a symlink loop), or the cell's own with a
    matching or other config fingerprint, with none from before mushin took
    them, or with none because its run had none: the cell reuses the first
    of its own whose fingerprint matches, else, when none of its own is
    from a run that took fingerprints (a sweep from before them), the first
    of its own with none to compare (or a dir with no record, which only
    its manifest names), and otherwise computes; no candidate makes it
    raise, and none of another cell's result is ever returned for it.

    Regression: unreleased (R06): a record without a fingerprint was
    reused after the cell's record with one was refused, so a resume under
    a changed config returned the old config's result, with no warning, and
    stamped it with the new config's fingerprint."""
    import sys

    from omegaconf import OmegaConf

    from mushin.workflows import _COMPUTE

    if sys.platform == "win32" and any(k == "unresolvable" for k, _ in candidates):
        return  # a symlink needs privileges there
    root = _fresh(tmp_path)
    wheres = []
    for i, (kind, chash) in enumerate(candidates):
        d = root / str(i)
        wheres.append(str(i))
        if kind == "unresolvable":
            (root / f"loop{i}").symlink_to(d)
            d.symlink_to(root / f"loop{i}")
            continue
        d.mkdir()
        write_metrics_sidecar(d, {"v": float(i)})
        if kind == "unreadable":
            (d / STATUS_FILE).write_text("{ cut short")
        elif kind in ("own", "own-legacy", "own-unfingerprinted", "other-cell"):
            fingerprint = {"own-legacy": "legacy", "own-unfingerprinted": None}
            _record(d, 9 if kind == "other-cell" else 1, fingerprint.get(kind, chash))
    key = combo_key({"x": 1})
    prior = _PriorCells(str(root), ("x",), {key: wheres[0]}, {key: tuple(wheres[1:])})
    runner = _runner(prior)
    cwd = root / "new"
    cwd.mkdir()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        value, _, record = runner._settle(
            OmegaConf.create({"x": 1}), cwd, {"x": 1}, "c", 0, write_cell_status
        )
    matching = [i for i, (k, h) in enumerate(candidates) if k == "own" and h == "c"]
    unchecked = [
        i for i, (k, _) in enumerate(candidates) if k in ("own-legacy", "no-record")
    ]
    fingerprinted = any(k in ("own", "own-unfingerprinted") for k, _ in candidates)
    chosen = (matching or ([] if fingerprinted else unchecked) or [None])[0]
    if chosen is None:
        assert value is _COMPUTE and record is None
    else:
        assert value == {"v": float(chosen)} and record is not None


# --------------------------------------------------------------------------
# A reuse or a cache hit written into a dir that holds another cell's
# completed record, killed between any two of its writes (R02).


class _Killed(BaseException):
    """A kill, as mushin sees it: nothing catches it."""


def _settled(root: Path, cwd: Path, kind: str):
    """``_settle``'s value and record function for cell x=1, whose result
    (1.5) is in an entry set aside (``kind`` "reuse"), or is a result its
    task returned None for ("reuse-none"), or in a ``cache_dir`` ("cache")."""
    from omegaconf import OmegaConf

    key = combo_key({"x": 1})
    prior = None
    if kind.startswith("reuse"):
        src = root / "src"
        src.mkdir()
        if kind == "reuse":
            digest = write_metrics_sidecar(src, {"v": 1.5})
            write_cell_status(
                src,
                status="completed",
                combo={"x": 1},
                attempt=1,
                config_hash="c",
                metrics=digest,
            )
        else:
            write_cell_status(
                src,
                status="completed",
                combo={"x": 1},
                attempt=1,
                config_hash="c",
                no_metrics=True,
            )
        prior = _PriorCells(str(root), ("x",), {key: set_aside(root, key, "src")})
    runner = _runner(prior)
    if kind == "cache":
        runner.cache_dir, runner.code_hash = str(root / "cache"), "h"
        write_metrics_sidecar(root / "cache" / runner._cache_key("c", None), {"v": 1.5})
    return runner._settle(
        OmegaConf.create({"x": 1}), cwd, {"x": 1}, "c", 0, write_cell_status
    )


@_SETTINGS
@given(kind=st.sampled_from(["reuse", "reuse-none", "cache"]), nth=st.integers(0, 4))
@example(kind="reuse", nth=1)  # the reported case: past the metrics file
@example(kind="reuse-none", nth=0)  # past the removal of the metrics file
@example(kind="cache", nth=1)
def test_a_kill_inside_a_reuse_never_leaves_another_cells_record_beside_its_result(
    tmp_path, monkeypatch, kind, nth
):
    """A cell reused from its set-aside entry (with metrics, or a None its
    task returned) or taken from a `cache_dir`, recorded in a dir that holds
    another cell's completed record and metrics (the grid moved the cells),
    killed before any of the writes that record it: the dir's record, when
    completed, is the reused cell's, or holds the metrics file it names,
    never one beside another cell's result or with none.

    Regression: unreleased (R02): the reuse wrote the metrics file before
    the record, so a kill between them left the other cell's completed
    record beside the reused cell's metrics; the next resume set them aside
    and reused them as the other cell's result."""
    from mushin import _sweep_io
    from mushin._sweep_io import read_metrics_sidecar_written

    root = _fresh(tmp_path)
    cwd = _cell(root, "1", 2, value=2.5)  # x=2's, completed, with its digest
    _, _, record = _settled(root, cwd, kind)
    assert record is not None
    real, calls = _sweep_io._atomic_write_text, []

    def kill_at_nth(*args, **kwargs):
        if len(calls) >= nth:
            raise _Killed
        calls.append(args[0])
        return real(*args, **kwargs)

    monkeypatch.setattr(_sweep_io, "_atomic_write_text", kill_at_nth)
    try:
        record()
    except _Killed:
        pass
    monkeypatch.undo()
    held = read_cell_status(cwd)
    if held["status"] != "completed":
        return  # 'running': no result for any cell
    if held["combo"] == {"x": 1}:
        expected = None if kind == "reuse-none" else {"v": 1.5}
    else:
        assert held["combo"] == {"x": 2}, held
        expected = {"v": 2.5}
    if expected is None:
        assert held.get("no_metrics") and not (cwd / METRICS_FILE).exists()
    else:
        assert read_metrics_sidecar_written(cwd, held["metrics"]) == expected


def test_a_metrics_file_the_record_did_not_write_is_not_reused(tmp_path):
    """A completed record beside a metrics file other than the one it names
    (its digest), as a write cut short leaves it, holds no result of its
    own: a resume does not reuse that file; it reuses the cell's next
    record, or, with none, runs the cell and says why.

    Regression: unreleased (R02): the reuse read whatever metrics file was
    beside the record, another cell's result included."""
    from omegaconf import OmegaConf

    from mushin.workflows import _COMPUTE

    root = _fresh(tmp_path)
    good, bad = root / "0", root / "1"
    good.mkdir()
    write_cell_status(
        good,
        status="completed",
        combo={"x": 1},
        attempt=1,
        config_hash="c",
        metrics=write_metrics_sidecar(good, {"v": 1.25}),
    )
    bad.mkdir()
    write_cell_status(
        bad,
        status="completed",
        combo={"x": 1},
        attempt=1,
        config_hash="c",
        metrics=write_metrics_sidecar(bad, {"v": 1.5}),
    )
    write_metrics_sidecar(bad, {"v": 9.5})  # another write's file
    key = combo_key({"x": 1})

    def settle(candidates):
        prior = _PriorCells(
            str(root), ("x",), {key: candidates[0]}, {key: candidates[1:]}
        )
        cwd = root / f"new{len(candidates)}"
        cwd.mkdir()
        return _runner(prior)._settle(
            OmegaConf.create({"x": 1}), cwd, {"x": 1}, "c", 0, write_cell_status
        )[0]

    with warnings.catch_warnings():
        warnings.simplefilter("error")  # the next record is reused: no warning
        assert settle(("1", "0")) == {"v": 1.25}
    said = (
        f"resume: cell 'x=1': the metrics file beside its record in {str(bad)!r} "
        "is not the one the record wrote (rewritten since, or a write cut "
        "short), so it is not the cell's result; the cell runs instead of "
        "being reused."
    )
    with pytest.warns(UserWarning, match=f"^{re.escape(said)}$"):
        assert settle(("1",)) is _COMPUTE


class _Lr(MultiRunMetricsWorkflow):
    @staticmethod
    def task(x, lr):
        _CALLS.append((x, lr))
        return dict(v=float(lr) + x / 100)


def test_a_later_record_of_a_cell_never_replaces_its_set_aside_entry(
    tmp_path, monkeypatch
):
    """A resume killed after its manifest but before it removed what it set
    aside, under another lr: its cells ran again into their dirs, and their
    earlier results stay set aside. A later resume under the first lr finds
    the newer records in the same dirs, sets them aside beside the earlier
    ones, never over them, and reuses the earlier results.

    Regression: unreleased (R02's sibling): an entry was named by its cell
    and dir alone, so setting aside the newer record replaced the earlier
    one, the only copy of the first lr's results, which then ran again."""
    wd = _fresh(tmp_path)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _Lr().run(x=multirun([1, 2]), lr=0.1, working_dir=str(wd))

        def killed(*args, **kwargs):
            raise _Killed

        monkeypatch.setattr(_sweep_io, "clear_displaced", killed)
        with pytest.raises(_Killed):
            _Lr().run(x=multirun([1, 2]), lr=0.2, working_dir=str(wd), resume=True)
        monkeypatch.undo()
        _CALLS.clear()
        wf = _Lr()
        wf.run(x=multirun([1, 2]), lr=0.1, working_dir=str(wd), resume=True)
    assert _CALLS == []
    assert wf.to_xarray()["v"].values.tolist() == [0.1 + 1 / 100, 0.1 + 2 / 100]


class _ByType(MultiRunMetricsWorkflow):
    @staticmethod
    def task(x):
        _CALLS.append(x)
        return dict(v=100.0 if isinstance(x, str) else 1.0)


def test_a_cell_of_another_type_with_the_same_key_does_not_claim_an_entry(
    tmp_path,
):
    """A resume over ``x="1"``, ``"2"`` takes the dirs of the earlier cells
    ``x=1``, ``2``, whose results it set aside. Those entries stay, though
    the two cells share a key (``x=1``), and a later resume over the ints
    reuses them rather than compute them again.

    Regression: an entry counted as claimed by any cell recorded completed
    under its key, so the strings' records let the ints' results go, the
    only copies of them."""
    wd = _fresh(tmp_path)
    sweep = dict(working_dir=str(wd))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _ByType().run(x=multirun([1, 2]), **sweep)
        _ByType().run(x=multirun(["1", "2"]), resume=True, **sweep)
        assert len(sum(_sweep_io.unclaimed_displaced(wd).values(), [])) == 2
        _CALLS.clear()
        wf = _ByType()
        wf.run(x=multirun([1, 2]), resume=True, **sweep)
    assert _CALLS == []
    assert wf.to_xarray()["v"].values.tolist() == [1.0, 1.0]


def test_an_entry_that_lost_its_record_is_not_taken_for_one_that_never_had_one(
    tmp_path, monkeypatch
):
    """A resume is killed before it removed what it set aside, and then one
    cell's status record goes from its dir and from its entry both (a copy or
    a sync that leaves it out, a disk that lost it). No record vouches for the
    metrics file left in either place, so the next resume, under another lr,
    runs the cell, and says whose record is gone.

    Regression: an entry named its cell's key whatever it held, for a cell of
    a sweep from before records, so one whose record was gone was read as such
    a cell's: the resume put the earlier lr's result among the new ones, with a
    warning that it was recorded before fingerprints, and recorded it as its
    own, so a later resume reused it without a word."""
    wd = _fresh(tmp_path)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _Lr().run(x=multirun([1, 2, 3]), lr=0.1, working_dir=str(wd))

        def killed(*args, **kwargs):
            raise _Killed

        monkeypatch.setattr(_sweep_io, "clear_displaced", killed)
        with pytest.raises(_Killed):
            _Lr().run(x=multirun([1, 2, 3]), lr=0.1, working_dir=str(wd), resume=True)
        monkeypatch.undo()
    records = [
        file
        for file in [
            *wd.glob(f"*/{STATUS_FILE}"),
            *wd.joinpath(*_sweep_io.DISPLACED_DIR).glob(f"*/{STATUS_FILE}"),
        ]
        if json.loads(file.read_text())["combo"] == {"x": 2}
    ]
    assert len(records) == 2, records
    for file in records:
        file.unlink()
    assert combo_key({"x": 2}) not in displaced_records(wd)
    _CALLS.clear()
    wf = _Lr()
    with pytest.warns(UserWarning, match="have no status record.*x=2.*each runs again"):
        wf.run(x=multirun([1, 2, 3]), lr=0.2, working_dir=str(wd), resume=True)
    assert sorted(_CALLS) == [(1, 0.2), (2, 0.2), (3, 0.2)]
    assert wf.to_xarray()["v"].values.tolist() == [0.2 + x / 100 for x in (1, 2, 3)]


class _KilledAtFour(MultiRunMetricsWorkflow):
    @staticmethod
    def task(x):
        if x == 4:
            raise _Killed
        _CALLS.append(x)
        return dict(v=float(x))


def test_a_sweep_from_before_records_survives_a_killed_resume(tmp_path):
    """A sweep from before records: its dirs hold metrics and no status record,
    and its manifest names no run. A resume whose new cells take those dirs is
    killed, so the old results are left in their entries alone. A later resume
    reuses them from there, since an entry made without a record says so."""
    wd = _fresh(tmp_path)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _KilledAtFour().run(x=multirun([1, 2]), working_dir=str(wd))
        for file in wd.glob(f"*/{STATUS_FILE}"):
            file.unlink()
        manifest = json.loads((wd / MANIFEST_FILE).read_text())
        del manifest["run_id"]
        (wd / MANIFEST_FILE).write_text(json.dumps(manifest))
        with pytest.raises(_Killed):
            _KilledAtFour().run(
                x=multirun([3, 4, 1, 2]), working_dir=str(wd), resume=True
            )
        assert read_cell_status(wd / "0")["combo"] == {"x": 3}  # over x=1's dir
        assert set(displaced_records(wd)) >= {combo_key({"x": x}) for x in (1, 2)}
        _CALLS.clear()
        wf = _KilledAtFour()
        wf.run(x=multirun([1, 2]), working_dir=str(wd), resume=True)
    assert _CALLS == []
    assert wf.to_xarray()["v"].values.tolist() == [1.0, 2.0]


def test_an_entry_an_earlier_mushin_made_without_a_record_is_not_read(tmp_path):
    """mushin 0.23.2 and earlier wrote the key of every cell they set aside,
    under another name: an entry of theirs with no record may have lost it, so
    the key in it does not make it a cell from before records."""
    root = _fresh(tmp_path)
    entry = root.joinpath(*_sweep_io.DISPLACED_DIR, "abc-0000")
    entry.mkdir(parents=True)
    write_metrics_sidecar(entry, {"v": 1.5})
    (entry / "mushin_displaced_key.txt").write_text(combo_key({"x": 1}))
    assert displaced_records(root) == {}
