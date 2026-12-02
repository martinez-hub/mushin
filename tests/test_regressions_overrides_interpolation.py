# Copyright 2023, MASSACHUSETTS INSTITUTE OF TECHNOLOGY
# SPDX-License-Identifier: MIT
"""Property tests for the fixed bugs in how a sweep reads back a value it
cannot read as written: an interpolation (`${...}`) each job resolved for
itself, swept or fixed, and a swept non-finite number, which its cell's
record stores tagged.

The invariant they share: a sweep reads the same, and every cell that ran
keeps its result, in the run, in a reload, and in a resume, however the
value resolves after the run (differently, or not at all). The companion
files hold the properties of how values are written and refused
(`test_regressions_overrides.py`) and of the grid
(`test_regressions_overrides_grid.py`).
"""

from __future__ import annotations

import itertools
import json
import math
import string
import tempfile
from pathlib import Path

import hypothesis.strategies as st
import pytest
import xarray as xr
from hypothesis import HealthCheck, example, given, settings
from omegaconf import OmegaConf

import mushin
from mushin import multirun
from mushin.workflows import BaseWorkflow, MultiRunMetricsWorkflow

# `tmp_path` is shared by every example of a test, so each example makes its
# own directory under it (`_fresh`): function-scoped, hence the suppression.
_TMP = dict(deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture])


def _fresh(tmp_path) -> Path:
    return Path(tempfile.mkdtemp(dir=tmp_path))


def _job_num() -> int:
    from hydra.core.hydra_config import HydraConfig

    return HydraConfig.get().job.num


def _keep(value) -> None:
    """Keep what the task received in its cell's dir (Hydra chdirs there)."""
    Path("seen.json").write_text(json.dumps(value))


def _kept(cell: Path):
    return json.loads((cell / "seen.json").read_text())


def _nan_safe(values) -> list:
    return [None if isinstance(v, float) and math.isnan(v) else v for v in values]


# --------------------------------------------------------------------------
# A fixed value that cannot be resolved once its jobs have run
# --------------------------------------------------------------------------


class _OwnHydra(MultiRunMetricsWorkflow):
    @staticmethod
    def task(x, out):
        _keep(out)
        return dict(v=float(x))


class _OnDirs(MultiRunMetricsWorkflow):
    @staticmethod
    def task(job_dir, out):
        return dict(v=0.0)


# Not `job.override_dirname`: it is made of the job's overrides, this value's
# own among them, so its job's Hydra recurses resolving it, as any
# self-referential config does, before mushin reads anything.
_HYDRA_KEYS = st.sampled_from(
    ["runtime.output_dir", "job.num", "job.name", "sweep.dir"]
)
_AFFIX = st.text(string.ascii_letters + "/_-", max_size=3)


@pytest.fixture
def no_caller_hydra_config():
    """Run with no HydraConfig installed in this process, and put back what
    was there afterwards. HydraConfig is process-global: an earlier test, or
    a Hydra app around the caller, can leave one installed, and reading a
    sweep's overrides back resolves `${hydra:...}` against it (pinned below
    as a strict xfail). Without this, the property below passed alone and
    failed after a test that left a HydraConfig behind."""
    from hydra.core.hydra_config import HydraConfig

    instance = HydraConfig.instance()
    saved = instance.cfg
    instance.cfg = None
    yield
    instance.cfg = saved


def _caller_hydra_config(output_dir: str):
    """The HydraConfig a `@hydra.main` app has installed while its body runs."""
    from hydra.conf import HydraConf

    cfg = OmegaConf.create({"hydra": OmegaConf.structured(HydraConf)})
    cfg.hydra.runtime.output_dir = output_dir
    cfg.hydra.job.name = "caller"
    return cfg


@settings(**_TMP, max_examples=5)  # each example runs two sweeps
@given(
    key=_HYDRA_KEYS,
    prefix=_AFFIX,
    suffix=_AFFIX,
    n=st.integers(1, 3),
)
@example(key="runtime.output_dir", prefix="", suffix="", n=2)
def test_a_fixed_hydra_interpolation_reads_back_without_stopping_anything(
    tmp_path, no_caller_hydra_config, key, prefix, suffix, n
):
    """A fixed value holding any `${hydra:...}` interpolation, which no
    driver can resolve after the run, lets run() finish, reads back the same
    in the run and in a reload (the value its jobs agree on, else as
    written), and reads as written in a later sweep over those jobs' dirs.
    Regression: 0.20.0 (6fa984b, #352): reading the sweep's overrides back
    resolved them, so `out="${hydra:runtime.output_dir}"` made run() raise
    after every cell had completed, and made a reload and
    `target_dir_multirun_overrides` raise."""
    out = f"{prefix}${{hydra:{key}}}{suffix}"
    base = _fresh(tmp_path)
    wf = _OwnHydra()
    wf.run(x=multirun(list(range(n))), out=out, working_dir=str(base / "a"))
    assert wf.is_complete
    seen = [_kept(d) for d in wf.multirun_working_dirs]
    expected = seen[0] if all(s == seen[0] for s in seen) else out
    loaded = _OwnHydra().load_from_dir(base / "a", "mushin_metrics.json")
    for w in (wf, loaded):
        assert w.multirun_task_overrides["out"] == expected
        assert w.to_xarray()["v"].values.tolist() == [float(x) for x in range(n)]
    later = _OnDirs()
    later.run(
        target_job_dirs=wf.multirun_working_dirs, out=out, working_dir=str(base / "b")
    )
    assert later.target_dir_multirun_overrides["out"] == [out] * n


@settings(**_TMP, max_examples=5)  # each example runs two sweeps
@given(
    key=st.sampled_from(["runtime.output_dir", "job.name"]),
    caller_dir=st.text(string.ascii_letters + "/_", min_size=1, max_size=8),
)
@example(key="runtime.output_dir", caller_dir="/app")
def test_a_later_sweep_reads_a_hydra_interpolation_as_written_inside_a_hydra_app(
    tmp_path, no_caller_hydra_config, key, caller_dir
):
    """A later sweep over a sweep's job dirs reads a fixed `${hydra:...}`
    value as those dirs hold it, whatever HydraConfig the reading process
    has installed (a `@hydra.main` app's own, while its body runs).

    Regression: none yet; found when the property above failed only after
    another test had left a HydraConfig installed. The #352 fix keeps the
    text only when resolution fails, and with a HydraConfig installed it
    succeeds against the wrong config."""
    from hydra.core.hydra_config import HydraConfig

    out = f"${{hydra:{key}}}"
    base = _fresh(tmp_path)
    first = _OwnHydra()
    first.run(x=multirun([0, 1]), out=out, working_dir=str(base / "a"))
    HydraConfig.instance().set_config(_caller_hydra_config(caller_dir))
    try:
        later = _OnDirs()
        later.run(
            target_job_dirs=first.multirun_working_dirs,
            out=out,
            working_dir=str(base / "b"),
        )
        assert later.target_dir_multirun_overrides["out"] == [out, out]
    finally:
        HydraConfig.instance().cfg = None


#: Reads a sweep dir back (``A``), as a MultiRunMetricsWorkflow and as a
#: plain BaseWorkflow, and a later sweep over its job dirs (``B``), printing
#: what each reads, in a new process; with ``APP`` set, inside the body of a
#: ``@hydra.main`` app, whose own HydraConfig is then installed.
_READ_BACK = """
import os, sys
from mushin.workflows import BaseWorkflow, MultiRunMetricsWorkflow

def read():
    first = MultiRunMetricsWorkflow().load_from_dir(
        os.environ["A"], "mushin_metrics.json"
    )
    plain = BaseWorkflow()
    plain.working_dir = os.environ["A"]
    later = MultiRunMetricsWorkflow().load_from_dir(
        os.environ["B"], "mushin_metrics.json"
    )
    print("READ:" + repr((
        first.multirun_task_overrides,
        plain.multirun_task_overrides,
        later.target_dir_multirun_overrides,
    )))

if os.environ.get("APP"):
    import hydra
    from mushin._hydra import (
        VERSION_BASE_DEFAULT, patch_hydra_main_parser, version_base_kwargs
    )

    patch_hydra_main_parser()
    hydra.main(**version_base_kwargs(VERSION_BASE_DEFAULT))(lambda cfg: read())()
else:
    read()
"""


def _read_back(a: Path, b: Path) -> str:
    first = MultiRunMetricsWorkflow().load_from_dir(a, "mushin_metrics.json")
    # A workflow that keeps no cell records reads the overrides' text from
    # multirun.yaml alone (`_override_texts`), where a value read through
    # the config (`${ref}`) is followed to the `${hydra:...}` it reads; a
    # MultiRunMetricsWorkflow reads an interpolated value from its cells.
    plain = BaseWorkflow()
    plain.working_dir = a
    later = MultiRunMetricsWorkflow().load_from_dir(b, "mushin_metrics.json")
    return repr(
        (
            first.multirun_task_overrides,
            plain.multirun_task_overrides,
            later.target_dir_multirun_overrides,
        )
    )


def _read_back_elsewhere(a: Path, b: Path, cwd: Path, app: bool) -> str:
    import os
    import subprocess
    import sys

    env = {**os.environ, "A": str(a), "B": str(b), "APP": "1" if app else ""}
    args = [sys.executable, "-c", _READ_BACK]
    if app:
        args += [f"hydra.run.dir={cwd / 'app'}", "hydra.job.name=an_app"]
    done = subprocess.run(
        args, cwd=cwd, env=env, capture_output=True, text=True, timeout=300
    )
    assert done.returncode == 0, done.stderr[-3000:]
    (line,) = [x for x in done.stdout.splitlines() if x.startswith("READ:")]
    return line[len("READ:") :]


class _Referring(MultiRunMetricsWorkflow):
    """Its config holds a `${hydra:...}` value, which an override can read
    (``${ref}``)."""

    @staticmethod
    def task(x, out, ref):
        return dict(v=float(x))


#: How an override reaches the `hydra` resolver: directly, nested in another
#: resolver's arguments, or through a config value it reads.
_REACHES = st.sampled_from(["direct", "nested", "through_config"])


@settings(**_TMP, max_examples=3)  # each example runs two sweeps, three reads
@given(
    key=st.sampled_from(["runtime.output_dir", "job.name", "job.num"]),
    reach=_REACHES,
    swept=st.booleans(),
    stale=st.text(string.ascii_letters + "/_", min_size=1, max_size=8),
)
@example(key="runtime.output_dir", reach="direct", swept=False, stale="/app")
# A key the stale HydraConfig and an app's own both hold, so that reading
# `${ref}` through to `${hydra:...}` and resolving it differ there.
@example(key="job.name", reach="through_config", swept=False, stale="x")
@example(key="runtime.output_dir", reach="through_config", swept=True, stale="x")
def test_a_hydra_interpolation_reads_back_from_the_sweep_dir_alone(
    tmp_path, no_caller_hydra_config, key, reach, swept, stale
):
    """For any override that reaches Hydra's `hydra` resolver (in its text,
    nested in another resolver, or through a config value it reads), fixed
    or swept, what a reload of the sweep (as a MultiRunMetricsWorkflow, and
    as a BaseWorkflow, which reads the overrides from multirun.yaml alone)
    and of a later sweep over its job dirs read back is a function of the
    sweep dirs alone: the same in this process with no HydraConfig
    installed, with a stale one installed, in a new process, and inside a
    `@hydra.main` app's body.

    Not a regression: found while fixing N07 (unreleased): the read-back
    resolved `${hydra:...}` against the HydraConfig of whatever process
    read it. Found in review: read only through MultiRunMetricsWorkflow,
    whose cells decide an interpolated value, this passed with the
    following of `${ref}` to its `${hydra:...}` removed."""
    from hydra.core.hydra_config import HydraConfig

    inner = f"${{hydra:{key}}}"
    out = {
        "direct": inner,
        # The default of a key no config holds: the `hydra` value itself.
        "nested": f"${{oc.select:no_such_key,{inner}}}",
        "through_config": "${ref}",
    }[reach]
    base = _fresh(tmp_path)
    first = _Referring(eval_task_cfg={"ref": inner})
    first.run(
        x=multirun([0, 1]),
        out=multirun([out, "plain"]) if swept else out,
        working_dir=str(base / "a"),
    )
    later = _OnDirs()
    later.run(
        target_job_dirs=first.multirun_working_dirs,
        out="o",
        working_dir=str(base / "b"),
    )
    reads = {"here": _read_back(base / "a", base / "b")}
    HydraConfig.instance().set_config(_caller_hydra_config(stale))
    try:
        reads["stale"] = _read_back(base / "a", base / "b")
    finally:
        HydraConfig.instance().cfg = None
    reads["new_process"] = _read_back_elsewhere(base / "a", base / "b", base, False)
    reads["hydra_app"] = _read_back_elsewhere(base / "a", base / "b", base, True)
    assert len(set(reads.values())) == 1, reads


# --------------------------------------------------------------------------
# A swept value each cell resolved for itself
# --------------------------------------------------------------------------


@pytest.fixture
def counter():
    """A resolver that gives a new value each time it is called."""
    count = itertools.count()
    OmegaConf.register_new_resolver("regress_count", lambda: f"c{next(count)}")
    yield "${regress_count:}"
    OmegaConf.clear_resolver("regress_count")


class _Cells(MultiRunMetricsWorkflow):
    """Keeps the swept `x` it received; its result is its job number, so
    each cell's result is its own, and none can stand in for another's."""

    @staticmethod
    def task(x, base, seed=0, name=""):
        _keep(x)
        return dict(v=float(_job_num()))


_PLAIN = st.sampled_from(["p", "q", "pq"])


@settings(**_TMP)
@given(
    second=st.sampled_from([None, "seed", "name"]),
    picks=st.lists(
        st.sampled_from(["plain", "base", "count", "job", "name"]),
        min_size=1,
        max_size=3,
    ),
    plains=st.lists(_PLAIN, min_size=3, max_size=3, unique=True),
)
@example(second="seed", picks=["count", "plain"], plains=["p", "q", "pq"])
@example(second="name", picks=["name", "plain"], plains=["p", "q", "pq"])
@example(second=None, picks=["job", "base"], plains=["p", "q", "pq"])
def test_a_swept_interpolation_keys_each_cell_as_it_ran(
    tmp_path, counter, second, picks, plains
):
    """Whatever an axis mixes (plain strings, `${base}`, a resolver that
    differs on every call, a job's own `${hydra:job.num}`, an interpolation
    of another swept value), the run finishes, every cell's result sits at
    its own grid slot (none NaN), an element whose cells resolved it
    differently keys as its text, and a reload reads the same dataset.
    Regression: 0.20.0 (f8ddfd3, #386): the swept value was resolved again
    when read back, so `${now:...}` or a counter left its cells NaN, and
    `${model_name}_x` or a swept `${hydra:...}` stopped run() and a
    reload."""
    texts = {
        "base": "${base}",
        "count": counter,
        "job": "${hydra:job.num}",
        "name": "${name}_x",
    }
    axis, used = [], iter(plains)
    for pick in picks:
        if pick == "name" and second != "name":
            pick = "base"
        element = next(used) if pick == "plain" else texts[pick]
        if element not in axis:
            axis.append(element)
    if not any("${" in e for e in axis):
        axis.append(counter)
    others = {
        "seed": dict(seed=multirun([0, 1])),
        "name": dict(name=multirun(["m1", "m2"])),
    }
    per_element = 2 if second else 1
    wd = _fresh(tmp_path)
    wf = _Cells()
    # x first, so job j ran element j // per_element (Hydra's product order).
    wf.run(x=multirun(axis), base="bv", working_dir=str(wd), **others.get(second, {}))
    assert wf.is_complete
    ds = wf.to_xarray()
    results = sorted(ds["v"].values.ravel().tolist())
    assert results == [float(j) for j in range(len(axis) * per_element)]
    coords = [str(c) for c in ds["x"].values]
    for j, text in enumerate(axis):
        jobs = range(j * per_element, (j + 1) * per_element)
        received = {json.dumps(_kept(wd / str(job))) for job in jobs}
        if len(received) > 1:
            assert coords[j] == text
    loaded = _Cells().load_from_dir(wd, "mushin_metrics.json")
    xr.testing.assert_equal(loaded.to_xarray(), ds)


# --------------------------------------------------------------------------
# A fixed value each job resolved for itself
# --------------------------------------------------------------------------

_STATE: dict = {}


@pytest.fixture
def state():
    """A resolver whose value the test sets: each job's own, by its job
    number, and another for anyone who reads it outside a job (the driver,
    a reload)."""

    def read():
        from hydra.core.hydra_config import HydraConfig

        if HydraConfig.initialized():
            per_job = _STATE["per_job"]
            return per_job[HydraConfig.get().job.num % len(per_job)]
        return _STATE["driver"]

    OmegaConf.register_new_resolver("regress_state", read)
    yield "${regress_state:}"
    OmegaConf.clear_resolver("regress_state")
    _STATE.clear()


class _Stamped(MultiRunMetricsWorkflow):
    @staticmethod
    def task(x, stamp):
        _keep(stamp)
        return dict(v=float(x))


@settings(**_TMP)
@given(per_job=st.lists(st.sampled_from(["u", "w"]), min_size=1, max_size=3))
@example(per_job=["u", "u"])
@example(per_job=["u", "w"])
def test_a_fixed_interpolation_reads_as_its_jobs_resolved_it_on_every_read(
    tmp_path, state, per_job
):
    """A fixed value written as an interpolation reads as the value every
    job resolved when they agree, else as its text, in the run and in every
    later reload, whatever it resolves to when read: the run's reading is
    kept. Regression: 0.20.0 (a5beab2, #392): it read as the reader resolved
    it at the time (`${now:%Y}` as the reload's year), not as the run's."""
    _STATE.update(per_job=per_job, driver="d0")
    wd = _fresh(tmp_path)
    wf = _Stamped()
    wf.run(x=multirun(list(range(len(per_job)))), stamp=state, working_dir=str(wd))
    assert [_kept(d) for d in wf.multirun_working_dirs] == per_job
    expected = per_job[0] if len(set(per_job)) == 1 else state
    assert wf.multirun_task_overrides["stamp"] == expected
    for later in ("d1", "d2"):  # it resolves differently on each later read
        _STATE["driver"] = later
        loaded = _Stamped().load_from_dir(wd, "mushin_metrics.json")
        assert loaded.multirun_task_overrides["stamp"] == expected


# --------------------------------------------------------------------------
# A swept non-finite number, which a cell's record stores tagged
# --------------------------------------------------------------------------

_COMBO_LEAVES = st.one_of(
    st.floats(),  # NaN and the infinities included
    st.none(),
    st.booleans(),
    st.integers(-3, 3),
    st.text(max_size=3),
)
_COMBO_VALUES = st.recursive(
    _COMBO_LEAVES, lambda kids: st.lists(kids, max_size=2), max_leaves=4
)


def _same_value(a, b) -> bool:
    """Equal and of one type throughout, a NaN equal to a NaN."""
    if type(a) is not type(b):
        return False
    if isinstance(a, float) and math.isnan(a):
        return math.isnan(b)
    if isinstance(a, list):
        return len(a) == len(b) and all(map(_same_value, a, b))
    return a == b


def _twins(combo: dict) -> list[dict]:
    """Combos one value away from ``combo`` that a record must not match:
    a NaN for a None and back, a bool for its int, an int for its float."""
    twins = []
    for name, value in combo.items():
        if isinstance(value, float) and math.isnan(value):
            twins.append({**combo, name: None})
        elif value is None:
            twins.append({**combo, name: float("nan")})
        elif isinstance(value, bool):
            twins.append({**combo, name: int(value)})
        elif isinstance(value, int):
            twins.append({**combo, name: float(value)})
    return twins


@settings(**_TMP)
@given(
    combo=st.dictionaries(
        st.text(string.ascii_lowercase, min_size=1, max_size=3),
        _COMBO_VALUES,
        min_size=1,
        max_size=3,
    )
)
@example(combo={"x": float("inf")})
@example(combo={"x": float("nan")})
@example(combo={"x": None, "y": True})
def test_a_cells_record_reads_back_as_the_cell_it_was_written_for(tmp_path, combo):
    """A cell's record reads back with every swept value as it was swept (a
    NaN or an infinity included), matches its own cell, and matches no cell
    one value away: a NaN is not None, True is not 1, 1 is not 1.0.
    Regression: 0.20.0 (e1203f9, #382): a record stored a swept NaN as null
    and read an infinity back as its tag, so a non-finite cell's record was
    not its own (show dropped it, its resume never found its checkpoint),
    and a NaN cell took a None cell's record for its own."""
    from mushin._resume import read_cell_status, same_cell, write_cell_status

    cell = _fresh(tmp_path)
    write_cell_status(cell, status="completed", combo=combo, attempt=1)
    back = read_cell_status(cell)["combo"]
    assert back.keys() == combo.keys()
    assert all(_same_value(back[k], combo[k]) for k in combo)
    assert same_cell(back, combo)
    for twin in _twins(combo):
        assert not same_cell(back, twin)


class _Counted(MultiRunMetricsWorkflow):
    """Counts its calls in its cell's dir: a resumed cell that is reused is
    never called again."""

    @staticmethod
    def task(x):
        with open("calls.log", "a") as log:
            log.write("call\n")
        return dict(v=1.0)


_NON_FINITE = st.sampled_from([float("inf"), float("-inf"), float("nan"), 0.5, -1.0])


@settings(**_TMP, max_examples=5)  # each example runs a sweep and its resume
@given(values=st.lists(_NON_FINITE, min_size=1, max_size=3, unique_by=str))
@example(values=[float("inf"), float("nan")])
def test_a_cell_swept_to_a_non_finite_value_is_shown_and_reused(tmp_path, values):
    """A sweep over any non-finite numbers lists every cell as completed
    under its own value in `mushin.show`, and a resume reuses every cell
    instead of running it again, with the same dataset. Regression: 0.20.0
    (e1203f9, #382): `show` dropped a finished swept-inf cell, and a resume
    re-ran a NaN cell, whose record read back as a swept None."""
    wd = _fresh(tmp_path)
    first = _Counted()
    first.run(x=multirun(values), working_dir=str(wd))
    rows = mushin.show(wd).rows
    assert sorted(map(str, _nan_safe(r["x"] for r in rows))) == sorted(
        map(str, _nan_safe(values))
    )
    assert {r["status"] for r in rows} == {"completed"}
    again = _Counted()
    again.run(x=multirun(values), working_dir=str(wd), resume=True)
    for cell in again.multirun_working_dirs:
        assert (cell / "calls.log").read_text().count("call") == 1
    xr.testing.assert_equal(again.to_xarray(), first.to_xarray())
