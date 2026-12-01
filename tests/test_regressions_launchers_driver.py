# Copyright 2023, MASSACHUSETTS INSTITUTE OF TECHNOLOGY
# SPDX-License-Identifier: MIT
"""Property tests for the fixed bugs of what mushin's submitit launchers do
in the driver before any job runs: which cells they settle without a job,
which configs they leave to their jobs, and what they hand submitit's
executor and each settled cell's Hydra snapshot; and which of the cells a
launch file names `mushin.show` lists as queued.

Each runs at the seam the fix lives in (the launcher's `_settled_in_driver`
and `_submit`, `_resolve_env_set`, the runner's `_reads_environment`,
`show`'s reading of launch files), with a stand-in runner, submitit's own
local executor and hand-written launch files, so nothing is queued.
"""

from __future__ import annotations

import contextlib
import os
import string
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest
from hypothesis import HealthCheck, example, given, settings
from hypothesis import strategies as st


def _fresh(tmp_path) -> Path:
    return Path(tempfile.mkdtemp(dir=tmp_path))


# --- cells the driver settles without a job (#359) -----------------------------


class _Driver:
    """A stand-in for mushin's runner in the driver: the cells in
    ``reusable`` need no job, and judging each gives ``said[n]``, a
    warning per text. Logs each judgement and each write."""

    _mushin_collects_dead_jobs = True

    def __init__(self, reusable, said=None, broken=()):
        self.reusable, self.said, self.broken = reusable, said or {}, broken
        self.log = []

    def settles_in_driver(self):
        return True

    def _reuses(self):
        return None

    def may_settle(self, idx, reuses):
        return True

    def settle_in_driver(self, ret):
        import warnings

        from hydra.core.utils import JobStatus

        self.log.append(("judge", ret.idx))
        for text in self.said.get(ret.idx, ()):
            warnings.warn(text, UserWarning)
        if ret.idx not in self.reusable:
            return None

        def write(n=ret.idx):
            if n in self.broken:
                raise OSError("disk full")
            self.log.append(("write", n))

        return JobStatus.COMPLETED, {"reused": float(ret.idx)}, [write]

    def reads_environment(self, ret):
        return False


def _driver_launcher(monkeypatch, driver):
    from omegaconf import OmegaConf

    from hydra_plugins.mushin_submitit.launcher import MushinLocalLauncher

    launcher = MushinLocalLauncher()
    launcher.task_function = driver
    launcher.config = OmegaConf.create({"hydra": {}})

    @contextlib.contextmanager
    def composed(overrides, idx, job_id):
        yield SimpleNamespace(idx=idx)

    monkeypatch.setattr(launcher, "_composed", composed)
    return launcher


_TEXTS = st.sampled_from(["module a changed", "past the file cap", "other"])


@st.composite
def _resumes(draw):
    """A resume over a reordered grid (#359): the prior run's grid (a subset
    of the seeds, in some order), this run's grid (every seed, in some
    order), and the seeds whose prior result is reusable (each had a prior
    cell). In the prior run seed ``s`` was in dir ``prior.index(s)``; in
    this one, ``grid.index(s)``: a reusable cell may take the dir another
    cell's prior result is in."""
    n = draw(st.integers(min_value=1, max_value=6))
    seeds = list(range(n))
    prior = draw(st.permutations(seeds))
    prior = prior[: draw(st.integers(min_value=0, max_value=n))]
    grid = draw(st.permutations(seeds))
    reusable = draw(st.sets(st.sampled_from(prior))) if prior else set()
    return prior, grid, reusable


@settings(deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(scenario=_resumes(), data=st.data())
# The reported case: [3,1,2] resumed after [1,2,3], seed 1 left to its job.
@example(scenario=([1, 2, 3], [3, 1, 2], {2, 3}), data=None)
def test_the_driver_settles_every_reusable_cell_and_shows_what_judging_them_said(
    monkeypatch, scenario, data
):
    """Over any resume of a reordered grid, every cell that needs no job is
    settled, whatever dir it takes (a resume reads each completed cell from
    where it set it aside before the launch, so no settled cell can rewrite
    a dir a job still reads its prior result from, #359), but one whose
    writes fail, which is submitted; every cell is judged before any is
    written; and the warnings judging the settled cells gave are shown, once
    per text, where those of a submitted cell are not (its job gives them).

    Regression: 0.20.0 (#359, f020fe7): settled cells took dirs that a cell
    left to its job read its prior result from; that was guarded by
    submitting such cells, which the cells set aside before the launch now
    make needless. Regression: unreleased (S07): what judging a settled cell
    warned of was never shown, since no job of its own judged it again."""
    import warnings

    import hydra_plugins.hydra_submitit_launcher  # noqa: F401 - declared: must import, not skip

    _, grid, reusable_seeds = scenario
    cells = range(len(grid))
    reusable = {n for n, seed in enumerate(grid) if seed in reusable_seeds}
    if data is None:  # the reported case: nothing else goes wrong
        broken, said = set(), {}
    else:
        broken = data.draw(st.sets(st.sampled_from(cells)))
        said = {i: data.draw(st.lists(_TEXTS, max_size=2)) for i in cells}
    driver = _Driver(reusable, said, broken)
    launcher = _driver_launcher(monkeypatch, driver)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        settled = set(launcher._settled_in_driver([[f"seed={s}"] for s in grid], 0))
    assert settled == reusable - broken
    judged = [i for what, i in driver.log if what == "judge"]
    written = [i for what, i in driver.log if what == "write"]
    assert driver.log == [("judge", i) for i in judged] + [
        ("write", i) for i in written
    ]
    assert sorted(written) == sorted(settled)
    shown = [
        str(w.message) for w in caught if "could not be settled" not in str(w.message)
    ]
    expected = {t for i in settled for t in said.get(i, ())}
    assert sorted(shown) == sorted(expected)


_SPACES = st.sampled_from(["", " ", "  ", "\t"])


@st.composite
def _environment_reads(draw):
    """An ``${oc.env:NAME}`` interpolation, spaced as OmegaConf accepts it,
    with or without a default and text around it."""
    s = [draw(_SPACES) for _ in range(4)]
    default = draw(st.sampled_from(["", ",fallback", ",${y}"]))
    read = f"${{{s[0]}oc.env{s[1]}:{s[2]}MUSHIN_TEST_VAR{default}{s[3]}}}"
    return (
        draw(st.sampled_from(["", "a", "x_"])) + read + draw(st.sampled_from(["", "b"]))
    )


_PLAIN = st.one_of(
    st.integers(),
    st.text(string.ascii_letters + " _-.", max_size=8),
    st.sampled_from(["${y}", "a${y}", "${oc.decode:'1'}"]),
)


@st.composite
def _configs_reading(draw, leaf):
    """A config of nested dicts and lists of plain values, with ``leaf``
    somewhere in it."""
    path = draw(st.lists(st.sampled_from(["dict", "list"]), max_size=3))
    node = leaf
    for kind in reversed(path):
        siblings = draw(st.lists(_PLAIN, max_size=2))
        node = (
            [*siblings, node]
            if kind == "list"
            else {
                **{f"k{i}": v for i, v in enumerate(siblings)},
                "inner": node,
            }
        )
    return {"y": "w", "top": node, "other": draw(_PLAIN)}


@settings(deadline=None)
@given(data=st.data(), in_env_set=st.booleans())
@example(data=None, in_env_set=False)
def test_a_config_that_reads_the_environment_is_never_judged_in_the_driver(
    data, in_env_set
):
    """A cell whose config, or ``hydra.job.env_set``, reads the environment
    (``${oc.env:...}``, spaced in any way OmegaConf accepts) is seen to, so
    the driver leaves it to its job, whose environment may differ; a config
    of plain values and other interpolations is not.

    Regression: 0.20.0 (#359, f020fe7, its review):
    a substring check missed ``${ oc.env : X }``, so the driver reused or
    cache-hit such a cell on the values its own environment held."""
    from omegaconf import OmegaConf

    from mushin.workflows import _reads_environment

    if data is None:  # the reported spelling, in the config itself
        read, config = "${ oc.env : MUSHIN_TEST_VAR }", None
    else:
        read = data.draw(_environment_reads())
        config = data.draw(_configs_reading(read))
    if config is None:
        config = {"y": "w", "top": read, "other": 1}
    with mock.patch.dict(os.environ, {"MUSHIN_TEST_VAR": "from-the-driver"}):
        # OmegaConf reads it as an environment read: what the job would do.
        assert "from-the-driver" in OmegaConf.create({"y": "w", "v": read}).v
    plain = {k: v for k, v in config.items() if k != "top"}
    job = {"env_set": {"N": read}} if in_env_set else {"env_set": {}}
    reading = SimpleNamespace(
        cfg=OmegaConf.create(plain if in_env_set else config),
        hydra_cfg=OmegaConf.create({"hydra": {"job": job}}),
    )
    assert _reads_environment(reading)
    not_reading = SimpleNamespace(
        cfg=OmegaConf.create(plain),
        hydra_cfg=OmegaConf.create({"hydra": {"job": {"env_set": {"N": "1"}}}}),
    )
    assert not _reads_environment(not_reading)


# --- the launcher's submission (Hydra 1.4's plugin) -----------------------------

_LOCAL_PARAMS = st.fixed_dictionaries(
    {},
    optional={
        "timeout_min": st.integers(min_value=1, max_value=10**4),
        "cpus_per_task": st.integers(min_value=1, max_value=64),
        "gpus_per_node": st.integers(min_value=0, max_value=8),
        "tasks_per_node": st.integers(min_value=1, max_value=8),
        "mem_gb": st.integers(min_value=1, max_value=512),
        # The local executor runs one node.
        "nodes": st.just(1),
        "name": st.text(string.ascii_letters + "_-", min_size=1, max_size=12),
        "stderr_to_stdout": st.booleans(),
        "max_num_timeout": st.integers(min_value=0, max_value=10),
    },
)


@settings(deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(
    params=_LOCAL_PARAMS,
    python=st.text(string.ascii_letters + string.digits + "/._-", min_size=1),
)
@example(params={"timeout_min": 1}, python="/opt/py")
def test_the_launchers_python_reaches_submitits_executor(
    tmp_path, monkeypatch, params, python
):
    """For any launcher config, with hydra-submitit-launcher 1.4's
    ``python`` (the interpreter a job runs) among it, submitit's own executor
    accepts every setting mushin's launcher sends it and runs the jobs with
    that interpreter.

    Regression: unreleased (#440, d6eebbf): mushin's copy of the plugin's
    submission sent ``python`` to `update_parameters`, where submitit raises
    a NameError, so every launch with it failed."""
    import inspect

    import hydra_plugins.hydra_submitit_launcher  # noqa: F401 - declared: must import, not skip
    import submitit
    from omegaconf import OmegaConf
    from submitit.local.local import LocalExecutor

    from hydra_plugins.mushin_submitit.launcher import MushinLocalLauncher

    # submitit's own executor is the judge here; one too old to run another
    # interpreter (a floor the plugin allows) has nothing to judge with.
    if "python" not in inspect.signature(LocalExecutor.__init__).parameters:
        pytest.skip("this submitit's executors take no `python`")
    submitted = []

    def map_array(executor, fn, *args):
        submitted.append((executor._executor.python, len(args[0])))
        return []

    monkeypatch.setattr(submitit.AutoExecutor, "map_array", map_array)
    folder = _fresh(tmp_path)
    launcher = MushinLocalLauncher(
        submitit_folder=str(folder / "%j"), python=python, **params
    )
    launcher.config = OmegaConf.create({"hydra": {"sweep": {"dir": str(folder)}}})
    launcher._submit([["seed=0"], ["seed=1"]], 0)
    assert submitted == [(python, 2)]


_ENV_VALUES = st.one_of(
    st.text(string.ascii_letters + string.digits + "_-.", max_size=8),
    st.integers(min_value=-(10**6), max_value=10**6),
    st.sampled_from(["${x}", "a${x}b", "${y}", "n${x}_${y}"]),
)


@given(
    values=st.dictionaries(
        st.text(string.ascii_uppercase, min_size=1, max_size=5),
        _ENV_VALUES,
        max_size=4,
    ),
    extra=st.sampled_from([None, "${missing}", "${oc.env:HOME}", "${ oc.env : HOME }"]),
)
@example(values={"N": "n${x}"}, extra=None)
@example(values={"N": "n${x}"}, extra="${oc.env:HOME}")
def test_a_settled_cells_env_set_is_resolved_all_or_nothing(values, extra):
    """On Hydra 1.4, ``hydra.job.env_set`` of a cell the driver settles is
    resolved as its job's `run_job` resolves it, all or nothing: every value
    takes its resolved value, unless one reads the environment (the job's
    may differ, and the runner reads that text to leave the cell to its
    job) or cannot be resolved here, when every value stays as written.

    Regression: unreleased (#440, d6eebbf): a settled cell's `.hydra/
    hydra.yaml` held the values as written where its job's held them
    resolved."""
    import hydra_plugins.hydra_submitit_launcher  # noqa: F401 - declared: must import, not skip
    from omegaconf import OmegaConf

    from hydra_plugins.mushin_submitit.launcher import _resolve_env_set

    env_set = dict(values)
    if extra is not None:
        env_set["EXTRA"] = extra
    cfg = OmegaConf.create({"x": 5, "y": "w", "hydra": {"job": {"env_set": env_set}}})
    written = OmegaConf.to_container(cfg.hydra.job.env_set, resolve=False)
    _resolve_env_set(cfg.hydra.job.env_set)
    after = OmegaConf.to_container(cfg.hydra.job.env_set, resolve=False)
    if extra is None:
        expected = {
            k: OmegaConf.create({"x": 5, "y": "w", "v": v}).v for k, v in values.items()
        }
        assert after == expected
    else:
        assert after == written


@settings(deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(
    major=st.integers(min_value=0, max_value=2),
    minor=st.integers(min_value=0, max_value=6),
    patch=st.integers(min_value=0, max_value=9),
    suffix=st.one_of(
        st.just(""),
        st.integers(min_value=1, max_value=9).map(lambda n: f".dev{n}"),
        st.integers(min_value=1, max_value=4).map(lambda n: f"rc{n}"),
    ),
)
@example(major=1, minor=4, patch=0, suffix=".dev3")
@example(major=1, minor=3, patch=8, suffix="")
def test_only_a_hydra_that_resolves_env_set_has_the_driver_resolve_it(
    monkeypatch, major, minor, patch, suffix
):
    """The driver resolves a settled cell's ``env_set`` exactly on the Hydra
    releases whose `run_job` does: 1.4 and later, but for 1.4.0.dev1 to
    dev5, which copy the values as written, as 1.3 does.

    Regression: unreleased (#440, d6eebbf, its review): the version check
    counted 1.4.0.dev1 to dev5 as resolving, so a cell settled there wrote
    resolved values where its job wrote text."""
    import hydra
    import hydra_plugins.hydra_submitit_launcher  # noqa: F401 - declared: must import, not skip

    from hydra_plugins.mushin_submitit.launcher import _run_job_resolves_env_set

    version = f"{major}.{minor}.{patch}{suffix}"
    monkeypatch.setattr(hydra, "__version__", version)
    early_dev = (major, minor, patch) == (1, 4, 0) and suffix in {
        f".dev{n}" for n in range(1, 6)
    }
    assert _run_job_resolves_env_set() is ((major, minor) >= (1, 4) and not early_dev)


# --- the cells `show` lists as queued (#411) -----------------------------------

_LAUNCHED_AT = 1_700_000_000 * 10**9  # the launch file's time, in ns
_RUN = "b" * 32


def _write_launch(root: Path, cells) -> None:
    """A launch file as mushin's SLURM launcher writes it, naming ``cells``
    (``(num, job_id, lr)``), written at `_LAUNCHED_AT`."""
    import json

    payload = {
        "schema": 1,
        "run_id": _RUN,
        "executor": "slurm",
        "folder": str(root / ".submitit"),
        "clusters": None,
        "host": "login1",
        "depth": 1,
        "cells": [{"num": n, "job_id": j, "combo": {"lr": lr}} for n, j, lr in cells],
    }
    path = root / "mushin_jobs" / f"{_RUN}.{cells[0][0]}.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(payload))
    os.utime(path, ns=(_LAUNCHED_AT, _LAUNCHED_AT))


@settings(deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(
    size=st.integers(min_value=2, max_value=6),
    reached=st.data(),
    with_number=st.booleans(),
)
# The reported case: a job of three cells, running its first.
@example(size=3, reached=None, with_number=True)
def test_show_lists_the_cells_a_job_has_not_reached_as_queued(
    tmp_path, size, reached, with_number
):
    """For a job that runs several cells in turn (one job id for all of
    them), `show` lists each cell the job has reached with its record's
    status, and every other cell of the launch as queued: a record naming
    the shared job id says which cell ran only by its job number, and one
    without a number retires none of them.

    Regression: 0.20.0 (#411): `show` took a record naming the job's id as
    a sign that every cell of the launch had started, so the cells the job
    had not reached got no row."""
    import mushin
    from mushin._resume import STATUS_FILE, write_cell_status

    if reached is None:
        statuses = ["running"]
    else:
        statuses = reached.draw(
            st.lists(
                st.sampled_from(["running", "completed", "failed"]),
                min_size=1,
                max_size=size - 1,
            )
        )
    root = _fresh(tmp_path)
    job = "100_0"
    lrs = [round(0.1 * (n + 1), 1) for n in range(size)]
    _write_launch(root, [(n, job, lrs[n]) for n in range(size)])
    for n, status in enumerate(statuses):
        cell = root / str(n)
        write_cell_status(
            cell,
            status=status,
            combo={"lr": lrs[n]},
            attempt=1,
            job_num=n if with_number else None,
            choices={} if with_number else None,
            run_id=_RUN,
            job_id=job,
        )
        # Written after the launch, as a job's record is.
        later = _LAUNCHED_AT + (n + 5) * 10**9
        os.utime(cell / STATUS_FILE, ns=(later, later))
    rows = mushin.show(root).rows
    for n, lr in enumerate(lrs):
        listed = sorted(row["status"] for row in rows if row["lr"] == lr)
        if n < len(statuses) and with_number:
            assert listed == [statuses[n]]
        elif n < len(statuses):
            # Its record's row, and the launch's cell still queued beside it.
            assert listed == sorted([statuses[n], "queued"])
        else:
            assert listed == ["queued"]
