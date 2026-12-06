# Copyright 2023, MASSACHUSETTS INSTITUTE OF TECHNOLOGY
# SPDX-License-Identifier: MIT
"""A ``cache_dir`` entry's metrics and provenance record are one
computation's.

Each cell that computed a result wrote its record, then its metrics, into
the entry of its key, in place. Two cells of one key (concurrent sweeps on
one ``cache_dir``) could interleave those writes, leaving one's metrics
beside the other's record, and a hit read the metrics and, later, the
record, which another writer could have replaced in between. An entry is now
published whole, by renaming a staged dir into place, and read as a pair.
"""

from __future__ import annotations

import os

from mushin import _sweep_io
from mushin._sweep_io import (
    METRICS_FILE,
    PROVENANCE_FILE,
    publish_cache_entry,
    read_cache_entry,
)


def _names(d):
    return sorted(os.listdir(d))


def test_an_entry_is_published_with_both_files_and_nothing_else(tmp_path):
    entry = tmp_path / "cache" / "k1"
    publish_cache_entry(entry, {"v": 1.0}, '{"run": "a"}')
    assert _names(entry) == sorted([METRICS_FILE, PROVENANCE_FILE])
    assert _names(entry.parent) == ["k1"]  # no stage left
    assert read_cache_entry(entry) == ({"v": 1.0}, '{"run": "a"}')


def test_an_entry_of_a_cell_without_a_record_has_none(tmp_path):
    entry = tmp_path / "k1"
    publish_cache_entry(entry, {"v": 1.0}, None)
    assert _names(entry) == [METRICS_FILE]
    assert read_cache_entry(entry) == ({"v": 1.0}, None)


def test_a_published_entry_is_kept(tmp_path):
    """Another cell of the key computed it: either result is the key's,
    and readers may be reading this one."""
    entry = tmp_path / "k1"
    publish_cache_entry(entry, {"v": 1.0}, '{"run": "a"}')
    publish_cache_entry(entry, {"v": 2.0}, '{"run": "b"}')
    assert read_cache_entry(entry) == ({"v": 1.0}, '{"run": "a"}')
    assert _names(tmp_path) == ["k1"]


def test_an_entry_without_metrics_is_replaced_whole(tmp_path):
    """A failed cell's entry loses its metrics (`_remove_cache_entry`); the
    record left there is not taken for the next computation's."""
    entry = tmp_path / "k1"
    entry.mkdir()
    (entry / PROVENANCE_FILE).write_text('{"run": "failed"}')
    publish_cache_entry(entry, {"v": 2.0}, None)
    assert read_cache_entry(entry) == ({"v": 2.0}, None)
    assert _names(tmp_path) == ["k1"]  # nothing set aside is left


def test_a_writer_that_publishes_first_wins_whole(tmp_path, monkeypatch):
    """Regression: two writers of one key, the second finishing while the
    first was writing, left the first's metrics beside the second's record.
    Now the entry is the second's, both files."""
    entry = tmp_path / "k1"
    real = _sweep_io.write_metrics_sidecar
    calls = []

    def write(job_dir, metrics):
        calls.append(metrics)
        digest = real(job_dir, metrics)
        if len(calls) == 1:  # the first writer, mid-publish
            publish_cache_entry(entry, {"v": 2.0}, '{"run": "b"}')
        return digest

    monkeypatch.setattr(_sweep_io, "write_metrics_sidecar", write)
    publish_cache_entry(entry, {"v": 1.0}, '{"run": "a"}')
    assert read_cache_entry(entry) == ({"v": 2.0}, '{"run": "b"}')
    assert _names(tmp_path) == ["k1"]


def test_a_read_that_sees_the_entry_replaced_reads_it_again(tmp_path, monkeypatch):
    """An entry replaced between the read of its metrics and of its record
    gives the new entry's pair, not the old metrics with the new record."""
    entry = tmp_path / "k1"
    entry.mkdir()
    (entry / METRICS_FILE).write_text('{"v": 1.0}')  # an entry left broken...
    (entry / PROVENANCE_FILE).write_text('{"run": "a"}')
    real = _sweep_io.read_provenance_text
    calls = []

    def read(cell_dir):
        calls.append(cell_dir)
        if len(calls) == 1:
            # ...whose metrics go, and another computation's is published.
            (entry / METRICS_FILE).unlink()
            publish_cache_entry(entry, {"v": 2.0}, '{"run": "b"}')
        return real(cell_dir)

    monkeypatch.setattr(_sweep_io, "read_provenance_text", read)
    assert read_cache_entry(entry) == ({"v": 2.0}, '{"run": "b"}')
    assert len(calls) == 2


def test_no_entry_and_one_without_metrics_read_as_none(tmp_path):
    assert read_cache_entry(tmp_path / "missing") is None
    (tmp_path / "k1").mkdir()
    (tmp_path / "k1" / PROVENANCE_FILE).write_text("{}")
    assert read_cache_entry(tmp_path / "k1") is None


def test_an_entry_from_before_records_reads_with_none(tmp_path):
    entry = tmp_path / "k1"
    entry.mkdir()
    (entry / METRICS_FILE).write_text('{"v": 3.0}')
    assert read_cache_entry(entry) == ({"v": 3.0}, None)
