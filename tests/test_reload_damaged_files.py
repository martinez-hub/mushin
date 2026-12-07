# Copyright 2023, MASSACHUSETTS INSTITUTE OF TECHNOLOGY
# SPDX-License-Identifier: MIT
"""What `load_from_dir` does with a sweep file it cannot read, file by file.

`mushin._hydra.load_yaml` raises ``OSError`` for a file that cannot be read
and ``YamlReadError`` (a ``ValueError``) for one that holds no config, and a
reader of a sweep dir catches exactly those. The decisions:

- the sweep's ``multirun.yaml`` is the grid: the reload raises;
- a cell's ``.hydra/config.yaml`` (and the ``hydra.yaml`` read for its job
  number) place and key the cell: the reload raises, naming the file, as it
  does for a missing ``config.yaml``;
- a cell's ``overrides.yaml``, read only to place the cell on an axis whose
  override holds an interpolation, is not needed whole: the same list is in
  its ``hydra.yaml`` (``hydra.overrides.task``), which the reload reads
  instead, so a completed cell keeps its result; with both damaged, a
  warning names them and the cell reloads without a result, never in
  silence.

Malformed bytes reach the readers through ``load_yaml``'s contract (the
seam is patched to it here, so these tests hold before and after the
contract's implementation lands); a file that cannot be read, or that holds
a config of another shape, is real."""

from __future__ import annotations

import itertools
import json
import math
import tempfile
import uuid
import warnings
from pathlib import Path

import pytest
from hypothesis import HealthCheck, example, given, settings
from hypothesis import strategies as st
from omegaconf import OmegaConf

from mushin import _hydra, multirun
from mushin import workflows as wfmod
from mushin._hydra import YamlReadError
from mushin._resume import STATUS_FILE
from mushin.workflows import MultiRunMetricsWorkflow

_SETTINGS = settings(
    deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture]
)
_RESOLVER = f"mushin_test_count_{uuid.uuid4().hex[:8]}"


@pytest.fixture(autouse=True)
def _counting_resolver():
    """Register the counting resolver only while this module's tests run.

    Registered at import, it stayed in OmegaConf's resolver table for the
    whole session (pytest imports every module to collect it), and Hydra's
    joblib launcher pickles that table to its workers: the closure's
    itertools.count cannot be pickled, so every joblib sweep later in the
    run failed before any job started."""
    count = itertools.count()
    OmegaConf.register_new_resolver(_RESOLVER, lambda: f"c{next(count)}")
    yield
    OmegaConf.clear_resolver(_RESOLVER)


class _Seeded(MultiRunMetricsWorkflow):
    @staticmethod
    def task(x, seed):
        return dict(v=float(seed) + 10.0 * (x == "b"))


def _fresh(tmp_path) -> Path:
    return Path(tempfile.mkdtemp(dir=tmp_path))


@pytest.fixture
def contract(monkeypatch):
    """`load_yaml` as its contract has it: an I/O failure is an OSError,
    anything else that keeps a file from being a config a YamlReadError."""
    real = _hydra.load_yaml

    def load_yaml(path):
        try:
            return real(path)
        except OSError:
            raise
        except Exception as error:
            raise YamlReadError(f"{path}: not a config ({error!r})") from error

    monkeypatch.setattr(_hydra, "load_yaml", load_yaml)
    monkeypatch.setattr(wfmod, "load_from_yaml", load_yaml)


def _sweep(wd: Path) -> list[float]:
    """A sweep whose `x` axis holds an interpolation each job resolves for
    itself, so a reload places each cell on it by the cell's overrides."""
    wf = _Seeded()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        wf.run(
            x=multirun(["${" + _RESOLVER + ":}", "b"]),
            seed=multirun([0, 1]),
            working_dir=str(wd),
        )
    return wf.to_xarray()["v"].values.ravel().tolist()


def _damage(path: Path, how: str) -> None:
    path.unlink()
    if how == "directory":  # cannot be read: an OSError
        path.mkdir()
    elif how == "bytes":  # holds no config: a YamlReadError
        path.write_bytes(b"\xff!!int a: [\n")
    elif how == "shape":  # a config, but no list of overrides
        path.write_text("{a: 1}\n")
    elif how == "unparsed":  # a list, but not overrides Hydra parses
        path.write_text("- 'x=('\n")


_HOW = st.sampled_from(["missing", "directory", "bytes", "shape", "unparsed"])


@_SETTINGS
@given(
    how=_HOW,
    hydra_too=st.booleans(),
    record_too=st.booleans(),
    cell=st.integers(0, 3),
)
@example(how="bytes", hydra_too=False, record_too=False, cell=0)  # the reported case
@example(how="shape", hydra_too=True, record_too=False, cell=1)
@example(how="shape", hydra_too=True, record_too=True, cell=1)
def test_a_cell_whose_overrides_file_is_damaged_keeps_its_result(
    tmp_path, contract, how, hydra_too, record_too, cell
):
    """Whatever damage a completed cell's overrides.yaml takes, a reload
    gives the cell its result, read through its hydra.yaml, else through
    the overrides its status record holds (#465). With its hydra.yaml's
    overrides damaged too, and a record that holds none (one written before
    records held them), a warning names the cell and both files' errors,
    and the cell is placed by its record's value: on the interpolated
    element (cells 0 and 1, the jobs' own counter values) it reloads
    without a result, on the written one ("b") with it.

    Regression: unreleased (reported by the load_yaml contract's review): a
    damaged overrides.yaml was swallowed, and the cell reloaded as NaN and
    not run, in silence, though its record and hydra.yaml held its place."""
    wd = _fresh(tmp_path)
    ran = _sweep(wd)
    snapshot = wd / str(cell) / ".hydra"
    _damage(snapshot / "overrides.yaml", how)
    if hydra_too:
        hydra = snapshot / "hydra.yaml"
        hydra.write_text(hydra.read_text().replace("    task:", "    tasks:", 1))
    if record_too:
        record = wd / str(cell) / STATUS_FILE
        held = json.loads(record.read_text())
        assert held.pop("overrides")
        record.write_text(json.dumps(held))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        back = _Seeded().load_from_dir(wd, "mushin_metrics.json")
        values = back.to_xarray()["v"].values.ravel().tolist()
    said = [str(w.message) for w in caught if "could not be read" in str(w.message)]
    if not (hydra_too and record_too):
        assert values == ran and back.is_complete and said == []
        return
    # The warning quotes the cell's dir as repr() does (backslashes doubled
    # on Windows).
    assert len(said) == 1 and repr(str(wd / str(cell))) in said[0], said
    # Cells in job order, as the grid lists them: x's elements, then seed.
    lost = [i for i, (v, r) in enumerate(zip(values, ran, strict=True)) if v != r]
    assert lost == ([cell] if cell < 2 else [])
    assert all(math.isnan(values[i]) for i in lost)
    assert back.is_complete == (cell >= 2)


@pytest.mark.parametrize("name", ["multirun.yaml", "0/.hydra/config.yaml"])
def test_a_damaged_grid_or_cell_config_fails_the_reload(tmp_path, contract, name):
    """The sweep's grid (multirun.yaml) and a cell's config, which keys it,
    cannot be done without: a reload of a dir where either holds no config
    raises, naming the file, and loads nothing."""
    wd = tmp_path / "s"
    _sweep(wd)
    (wd / name).write_bytes(b"a: [\n")
    wf = _Seeded()
    with pytest.raises(YamlReadError, match=str(wd / name).replace("\\", "\\\\")):
        wf.load_from_dir(wd, "mushin_metrics.json")
    assert wf.multirun_working_dirs is None
