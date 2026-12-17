# Copyright 2023, MASSACHUSETTS INSTITUTE OF TECHNOLOGY
# SPDX-License-Identifier: MIT
"""Every reader of a sweep (a reload, `show` and the views that read cells
as it does) reads the sweep's ``multirun.yaml``, at its root, for what its
jobs share: the run that launched them, the grid, and the folder of each
job's Hydra snapshot. One that does not say it (damaged, edited, or read
while Hydra writes it) is said to be so, naming the file, and a snapshot
folder no reader could find is refused before the run."""

from __future__ import annotations

import shutil
import warnings

import pytest
from hypothesis import given
from hypothesis import strategies as st

import mushin
from mushin import MultiRunMetricsWorkflow, multirun
from mushin._hydra import YamlReadError
from mushin._sweep_io import MULTIRUN_FILE


class Scored(MultiRunMetricsWorkflow):
    @staticmethod
    def task(a, seed):
        if a == 2 and seed == 1:
            raise RuntimeError("boom")
        return dict(score=10.0 * a + seed)


def _sweep(wd, **kwargs):
    with warnings.catch_warnings():
        # The failed cell's warning: not what these tests are about.
        warnings.simplefilter("ignore")
        Scored().run(
            a=multirun([1, 2]),
            seed=multirun([0, 1]),
            working_dir=wd,
            on_error="nan",
            **kwargs,
        )


def _rows(root):
    """`show`'s rows of ``root``, its progress line, and the text of each
    warning it gave."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        shown = mushin.show(root)
    rows = sorted((r["a"], r["seed"], r["status"], r.get("score")) for r in shown.rows)
    progress = shown.progress
    if progress is not None:
        progress = (progress.cells, progress.completed, progress.failed)
    return rows, progress, [str(w.message) for w in caught]


def _reload(root):
    """The reload's scores, failures and skipped cells of ``root``."""
    wf = Scored().load_from_dir(root, "mushin_metrics.json")
    ds = wf.to_xarray()
    return (
        str(ds["score"].values.round(3).tolist()),
        sorted(f["combo"] for f in wf.failures),
        sorted(s["combo"] for s in wf.skipped),
    )


@pytest.mark.parametrize("subdir", [".cfg_${hydra.job.num}", "${now:%H%M%S%f}"])
def test_run_refuses_a_snapshot_folder_each_job_names_for_itself(tmp_path, subdir):
    """Each job resolves ``hydra.output_subdir`` for itself, so it may write
    its snapshot in a folder of its own (by its number, or the clock), while
    every reader finds each job's snapshot by the one folder the sweep's
    multirun.yaml names. run() succeeded, then every reader raised (an
    unresolvable job number) or read another folder: it is refused before
    any job runs."""
    ran = []

    class W(MultiRunMetricsWorkflow):
        @staticmethod
        def task(x):
            ran.append(x)
            return dict(v=float(x))

    with pytest.raises(
        ValueError, match=r"hydra\.output_subdir=.* is an interpolation"
    ):
        W().run(
            x=multirun([1, 2]),
            overrides=[f"hydra.output_subdir={subdir}"],
            working_dir=tmp_path,
        )
    assert ran == []
    assert not (tmp_path / MULTIRUN_FILE).exists()


def test_a_sweep_whose_snapshot_folder_no_reader_finds_is_said_so(
    tmp_path, monkeypatch
):
    """A sweep a mushin before the refusal above ran with a snapshot folder
    of each job's own: the reload raises an error naming the file and the
    setting, where it raised OmegaConf's InterpolationToMissingValueError,
    and `show` warns of the file and still lists the cells by their
    records."""
    # raising=False: a mushin before the refusal has none to turn off.
    monkeypatch.setattr(
        "mushin._hydra.refuse_interpolated_output_subdir",
        lambda cfg: None,
        raising=False,
    )
    _sweep(tmp_path, overrides=["hydra.output_subdir=.cfg_${hydra.job.num}"])
    monkeypatch.undo()
    with pytest.raises(YamlReadError, match=r"multirun\.yaml.*hydra\.output_subdir"):
        _reload(tmp_path)
    rows, progress, said = _rows(tmp_path)
    assert len(rows) == 4
    assert progress is None
    assert any("multirun.yaml" in s and "hydra.output_subdir" in s for s in said)


@pytest.mark.parametrize(
    ("text", "names", "warned"),
    [
        ("a: 1\n", "holds no `hydra` node", True),
        (
            "hydra:\n  run:\n    dir: x\n",
            "holds no list at hydra.overrides.task",
            False,
        ),
        (
            "hydra:\n  overrides:\n    task:\n    - a=[\n",
            "an override at hydra.overrides.task that Hydra's parser does not take",
            False,
        ),
    ],
)
def test_a_multirun_yaml_that_is_not_a_sweeps_is_said_so(tmp_path, text, names, warned):
    """A multirun.yaml with no ``hydra`` node, no task overrides, or one
    Hydra's parser refuses: the reload raises an error naming the file and
    what it lacks, where it raised OmegaConf's ConfigAttributeError (or
    Hydra's parse error), and `show`, which raised too, lists the cells by
    their records, with no progress line. With no ``hydra`` node it warns
    of the file; one that names no run is read as a sweep's from before
    runs were named, which `show` scopes by its manifest."""
    _sweep(tmp_path)
    (tmp_path / MULTIRUN_FILE).write_text(text, encoding="utf-8")
    with pytest.raises(YamlReadError, match="multirun.yaml") as raised:
        _reload(tmp_path)
    assert names in str(raised.value)
    rows, progress, said = _rows(tmp_path)
    assert len(rows) == 4
    assert progress is None
    assert any(names in s for s in said) == warned


@pytest.fixture(scope="module")
def resumed(tmp_path_factory):
    """A finished sweep, and the multirun.yaml its resume writes over the
    sweep's: ``(root, before, written, (show, reload) before, show after)``.
    The root holds the finished sweep; each test writes a prefix of the
    resume's multirun.yaml there, as a reader sees it while Hydra writes
    it, and puts the sweep's own back."""
    base = tmp_path_factory.mktemp("resumed")
    root = base / "sweep"
    _sweep(root)
    shutil.copytree(root, base / "finished")
    before = (root / MULTIRUN_FILE).read_bytes()
    _sweep(root, resume=True)
    written = (root / MULTIRUN_FILE).read_bytes()
    shutil.rmtree(root)
    shutil.copytree(base / "finished", root)
    rows, progress, _ = _rows(root)
    seen_before = (rows, progress, _reload(root))
    (root / MULTIRUN_FILE).write_bytes(written)
    after_rows, after_progress, _ = _rows(root)
    (root / MULTIRUN_FILE).write_bytes(before)
    return root, before, written, seen_before, (after_rows, after_progress)


def _read_part_written(resumed, offset):
    """What `show` and the reload give while the first ``offset`` bytes of
    the resume's multirun.yaml are written over the sweep's: `show` lists
    the finished sweep's cells (with no progress line while the file says
    no run), or the resume's state once the file is whole; the reload gives
    the finished sweep's result, or raises an error naming the file (the
    file holds part of what Hydra writes) or saying no job of the resume
    has started. Neither raises anything else, nor gives another result."""
    root, before, written, (rows, progress, reloaded), after = resumed
    (root / MULTIRUN_FILE).write_bytes(written[:offset])
    try:
        shown_rows, shown_progress, _ = _rows(root)
        assert (shown_rows, shown_progress) in ((rows, progress), (rows, None), after)
        try:
            assert _reload(root) == reloaded
        except YamlReadError as error:
            assert "multirun.yaml" in str(error)
        except FileNotFoundError as error:
            assert "has started yet" in str(error)
    finally:
        (root / MULTIRUN_FILE).write_bytes(before)


def _marked_offsets(written: bytes) -> list[int]:
    """Every offset of the two stretches of the file where a reader went
    wrong: the start of the ``hydra.overrides`` node, where a prefix cut it
    short as a string (``overrides:\\n    hy``), and its ``task`` list,
    where a prefix holds the run's name (in ``hydra.overrides.hydra``,
    written before it) and part of the grid. Each other offset is drawn by
    the property test below. Searched in the bytes, with the file's own line
    ending: Hydra writes ``\\r\\n`` on Windows."""
    nl = b"\r\n" if b"\r\n" in written else b"\n"
    start = written.index(b"  overrides:" + nl)
    hydra = written.index(b"    - ", start)
    task = written.index(b"    task:" + nl, start)
    end = written.index(b"  job:" + nl, task)
    return [*range(start, hydra), *range(task, end + 1)]


def test_a_multirun_yaml_read_while_hydra_writes_it(resumed):
    """Hydra writes a resume's multirun.yaml in place, over the finished
    sweep's: a reader that reads it part written gives the sweep as it was,
    as it will be, or an error naming the file. A prefix that cut
    ``hydra.overrides`` short made `show` and every view raise
    AttributeError, and one that held the run's name and part of the grid
    gave a reload over the wrong grid (an axis cut to a fixed value), with
    no word."""
    for offset in _marked_offsets(resumed[2]):
        _read_part_written(resumed, offset)


@given(data=st.data())
def test_any_prefix_of_a_multirun_yaml_reads_as_before_or_after(resumed, data):
    """The property above, at any offset of the file."""
    offset = data.draw(st.integers(0, len(resumed[2])))
    _read_part_written(resumed, offset)
