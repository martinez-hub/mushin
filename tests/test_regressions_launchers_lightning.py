# Copyright 2023, MASSACHUSETTS INSTITUTE OF TECHNOLOGY
# SPDX-License-Identifier: MIT
"""Property tests for the fixed bugs of mushin's Lightning integration:
`HydraDDP`/`HydraFSDP`'s launcher (which entry point each child rank runs,
the children it tracks, the stagger between them, the run dir it hands
them), `MetricsCallback`'s series, and the experiment and checkpoint
loaders.

No GPU is needed: the launcher is driven with Lightning's single-node
environment and `_subprocess_call` captured, as
`tests/test_lightning_launchers.py` does, so no child process starts.
"""

from __future__ import annotations

import contextlib
import math
import os
import string
import subprocess
import tempfile
import warnings
from pathlib import Path, PurePosixPath, PureWindowsPath
from unittest import mock

import pytest
from hypothesis import HealthCheck, example, given, settings
from hypothesis import strategies as st

from mushin._hydra import JobContext
from mushin._sweep_io import ERROR_FILE

# `tmp_path` is shared by every example of a test, so each example makes its
# own directory under it.
_PER_EXAMPLE_DIRS = settings(
    deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture]
)

# Trainer's entry points, and the private method each hands its strategy's
# launcher (the name `_HydraReattachLauncher.launch` maps to a child's mode).
_ENTRY_POINTS = ("fit", "validate", "test", "predict")

# Any text an environment variable can hold (encodable, no NUL).
_ENV_TEXT = st.text(st.characters(codec="utf-8", exclude_characters="\x00"), max_size=8)


def _fresh(tmp_path) -> Path:
    return Path(tempfile.mkdtemp(dir=tmp_path))


@contextlib.contextmanager
def _launched_children(delay=None, child=None):
    """Patch the launcher module so `launch` spawns nothing: each child's
    `_subprocess_call` arguments, the sleeps between them, the process
    observer's and the thread cap's arguments are recorded. ``child(local)``
    makes the stand-in for a child's Popen (by default, one that exits
    cleanly, which the launch reaps once its stage returns). The
    environment (which `_call_children_scripts` exports into) is restored
    after."""
    import mushin.lightning.launchers as L

    seen = {
        "children": [],
        "sleeps": [],
        "observed": [],
        "handed": [],
        "observers": [],
        "threads": [],
    }

    def subprocess_call(
        local_rank,
        global_rank,
        testing,
        predicting,
        validating,
        ckpt_path=None,
        weights_only=None,
        stage=None,
    ):
        # stands in for the child's Popen
        proc = (
            _Child(9000 + local_rank, 0, False) if child is None else child(local_rank)
        )
        seen["children"].append(
            dict(
                local=local_rank,
                rank=global_rank,
                testing=testing,
                predicting=predicting,
                validating=validating,
                ckpt_path=ckpt_path,
                weights_only=weights_only,
                proc=proc,
            )
        )
        return proc

    with mock.patch.dict(os.environ), contextlib.ExitStack() as stack:
        # LightningEnvironment creates processes externally when LOCAL_RANK
        # (or a rank variable) is set: cleared, so the spawning branch runs.
        for name in ("LOCAL_RANK", "NODE_RANK", "WORLD_SIZE", "RANK", "MASTER_PORT"):
            os.environ.pop(name, None)
        if delay is None:
            os.environ.pop("MUSHIN_DDP_LAUNCH_DELAY", None)
        else:
            os.environ["MUSHIN_DDP_LAUNCH_DELAY"] = delay
        stack.enter_context(mock.patch.object(L, "_subprocess_call", subprocess_call))
        stack.enter_context(
            mock.patch.object(L, "sleep", lambda s: seen["sleeps"].append(s))
        )
        # mushin's observer, kept from running: what it was given to watch
        # (the launcher's live list of the children in the stage), and the
        # observer itself, to look through by hand.
        stack.enter_context(
            mock.patch.object(
                L._RankObserver,
                "start",
                lambda self: (
                    seen["observed"].append(self._launcher._in_stage),
                    seen["handed"].append(list(self._launcher._in_stage)),
                    seen["observers"].append(self),
                ),
            )
        )
        stack.enter_context(
            mock.patch.object(
                L,
                "_set_num_threads_if_needed",
                lambda num_processes: seen["threads"].append(num_processes),
            )
        )
        try:
            yield seen
        finally:
            # The launch's record of what it exported, and of what each
            # variable held before: os.environ is put back above. A NODE_RANK
            # left in the record was put back by a later test's teardown
            # between two stages, the second started as node 1 of a one-node
            # run, and it hung (the leak guard now checks the record).
            L._MUSHIN_SET_ENV.clear()
            L._EARLIER_ENV.clear()


def _impl(entry):
    """A stand-in for the Trainer's private method for ``entry``, named as
    Lightning names it."""

    def impl():
        return entry

    impl.__name__ = f"_{entry}_impl"
    return impl


def _child_runs(child) -> list[str]:
    """The Trainer methods `_pl_main`'s task calls in a child rank given the
    flags the launcher passed it."""
    from unittest.mock import MagicMock

    from mushin.lightning._pl_main import task

    trainer = MagicMock()
    task(
        trainer,
        object(),
        datamodule=None,
        pl_testing=child["testing"],
        pl_predicting=child["predicting"],
        pl_validating=child["validating"],
        pl_local_rank=child["local"],
    )
    return [e for e in _ENTRY_POINTS if getattr(trainer, e).called]


@settings(deadline=None)
@given(
    entry=st.sampled_from(_ENTRY_POINTS),
    devices=st.integers(min_value=1, max_value=8),
    nodes=st.integers(min_value=1, max_value=4),
)
@example(entry="validate", devices=2, nodes=1)  # the reported case
def test_every_child_rank_runs_the_entry_point_rank_0_runs(entry, devices, nodes):
    """Whichever Trainer entry point rank 0 runs under `HydraDDP` (fit,
    validate, test, predict), on any number of devices and nodes, each child
    rank the launcher starts runs that same entry point, and only it.

    Regression: 0.10.0 (5b1f148, #117): `trainer.validate()` was not mapped,
    so the child ranks ran `fit` while rank 0 validated, a collective
    mismatch that hangs or crashes."""
    from lightning_fabric.plugins.environments import LightningEnvironment

    import mushin.lightning.launchers as L

    with _launched_children() as seen:
        launcher = L._HydraReattachLauncher(
            cluster_environment=LightningEnvironment(),
            num_processes=devices,
            num_nodes=nodes,
        )
        assert launcher.launch(_impl(entry), trainer=None) == entry
    assert len(seen["children"]) == devices - 1
    for child in seen["children"]:
        assert _child_runs(child) == [entry]


@settings(deadline=None)
@given(
    devices=st.integers(min_value=1, max_value=8),
    nodes=st.integers(min_value=1, max_value=4),
    node_rank=st.integers(min_value=0, max_value=3),
    delay=st.one_of(
        st.none(),
        st.floats(min_value=0, max_value=60, allow_nan=False).map(repr),
        _ENV_TEXT,
    ),
)
@example(devices=4, nodes=1, node_rank=0, delay=None)
def test_the_launcher_owns_every_child_rank_it_starts(devices, nodes, node_rank, delay):
    """On any number of devices and nodes, the launcher keeps a handle on
    each child rank it starts (local ranks 1 to devices - 1, with their
    global ranks), hands those same children to Lightning's process
    observer, which stops every rank if one dies mid-stage, caps each rank's
    thread pool for that many processes, and staggers the children by one
    fixed delay.

    Regression: 0.9.0 (78e8386, #109): `self.procs` stayed empty and no
    observer ran, so a crash of rank 0 orphaned its children holding GPU
    memory, and kill/signal forwarding did nothing. 0.9.0 (5cb4062, #111):
    each child waited a random 1 to 5 s, compounding over a sweep."""
    from lightning_fabric.plugins.environments import LightningEnvironment

    import mushin.lightning.launchers as L

    node_rank %= nodes
    with _launched_children(delay) as seen:
        # This node's rank, as a multi-node launch sets it; without
        # LOCAL_RANK, Lightning's environment still spawns the children here.
        os.environ["NODE_RANK"] = str(node_rank)
        launcher = L._HydraReattachLauncher(
            cluster_environment=LightningEnvironment(),
            num_processes=devices,
            num_nodes=nodes,
        )
        expected_delay = L._interrank_delay()
        launcher.launch(_impl("fit"), trainer=None)
    children = seen["children"]
    assert [c["local"] for c in children] == list(range(1, devices))
    assert [c["rank"] for c in children] == [
        node_rank * devices + local for local in range(1, devices)
    ]
    assert launcher.procs == [c["proc"] for c in children]
    # The observer watched them through the stage (what it was handed), and
    # had them taken back once the stage returned and they were reaped.
    assert seen["handed"] == [launcher.procs] and seen["observed"] == [[]]
    assert seen["threads"] == [devices]
    assert seen["sleeps"] == [expected_delay] * (devices - 1)


class _Child:
    """A child rank's `Popen`: waited on, it exits with ``code``, or never on
    its own (None); a kill ends it (SIGKILL's -9), unless it is ``stuck`` (a
    process blocked in the kernel). Records each wait's timeout."""

    def __init__(self, pid, code, stuck):
        self.pid, self.code, self.stuck = pid, code, stuck
        self.returncode = None
        self.waits = []

    def poll(self):
        return self.returncode

    def wait(self, timeout=None):
        self.waits.append(timeout)
        if self.returncode is None and self.code is not None:
            self.returncode = self.code
        if self.returncode is None:
            raise subprocess.TimeoutExpired("rank", timeout)
        return self.returncode

    def kill(self):
        if self.returncode is None and not self.stuck:
            self.code = -9


# How a child rank ends once the stage is over: exits with a code of its own,
# or does not exit, and then is killed, or is stuck past a kill.
_ENDINGS = st.one_of(
    st.integers(min_value=-15, max_value=3).map(lambda code: ("exits", code)),
    st.sampled_from([("hangs", False), ("hangs", True)]),
)


@settings(deadline=None)
@given(endings=st.lists(_ENDINGS, min_size=1, max_size=6), failed=st.booleans())
@example(endings=[("exits", 0)], failed=False)  # the reported case
@example(endings=[("hangs", False)], failed=False)
@example(endings=[("exits", 1), ("hangs", False)], failed=True)
def test_every_child_rank_is_reaped_when_its_stage_is_over(endings, failed):
    """However the child ranks end once rank 0's stage is over (each exits
    with any code, or does not exit, killable or not), and whether the stage
    ended or failed on rank 0, each one that can be stopped is reaped (its
    exit code on its Popen; one that would not exit, killed), with no wait
    past the bound after a stage that ended and none at all after one that
    failed, and taken back from mushin's observer, which then finds
    nothing to act on. After a stage that ended, any rank that did not end
    cleanly (exited with an error, was killed) fails it: the launch raises,
    naming exactly those ranks by rank and pid, and it warns of nothing.
    After one that failed, only a rank still running after it was killed is
    named, in a warning.

    Regression: unreleased (found in review): nothing but Lightning's
    observer, which polls every 5 s, waited on a child rank (since 0.9.0,
    78e8386, #109; nothing at all before), so one that had exited stayed a
    zombie until then, and warned that it was "still running" (a
    ResourceWarning) if the process ended first. And (found in a later
    review) a rank that did not end cleanly after the stage was a warning,
    so the job completed."""
    import torch
    from lightning_fabric.plugins.environments import LightningEnvironment
    from pytorch_lightning.accelerators import CPUAccelerator

    import mushin.lightning.launchers as L
    from mushin.lightning import HydraDDP

    children = {}

    def child(local):
        kind, value = endings[local - 1]
        code, stuck = (value, False) if kind == "exits" else (None, value)
        children[local] = _Child(4000 + local, code, stuck)
        return children[local]

    def stage():
        if failed:
            raise ValueError("the stage failed on rank 0")

    with _launched_children(child=child) as seen:
        strategy = HydraDDP(
            accelerator=CPUAccelerator(),
            cluster_environment=LightningEnvironment(),
            parallel_devices=[torch.device("cpu")] * (len(endings) + 1),
        )
        strategy._configure_launcher()
        unclean = [
            kind == "hangs" or value != 0 for kind, value in endings
        ]  # the ranks a stage that ended leaves unclean
        raised = None
        with warnings.catch_warnings(record=True) as said:
            warnings.simplefilter("always")
            if failed:
                with pytest.raises(ValueError):
                    strategy.launcher.launch(stage, trainer=None)
                strategy.teardown()  # as Lightning tears down a failed stage
            elif any(unclean):
                # Its function returned: the launch reaps, and fails.
                with pytest.raises(RuntimeError, match="not cleanly") as raised:
                    strategy.launcher.launch(stage, trainer=None)
            else:
                strategy.launcher.launch(stage, trainer=None)
    (observer,) = seen["observers"]
    assert seen["observed"] == [[]]  # every child taken back from it
    assert observer.look() is False and strategy.launcher._failure is None

    failed_ranks, warned_ranks = set(), set()
    for local, proc in children.items():
        kind, value = endings[local - 1]
        if kind == "exits":
            assert proc.returncode == value
        elif not value:
            assert proc.returncode == -9  # killed, then reaped
        first = proc.waits[0]
        assert (first == 0) if failed else (0 < first <= L._RANK_EXIT_TIMEOUT)
        name = f"rank {local} (pid {proc.pid})"
        if failed and kind == "hangs" and value:
            warned_ranks.add(name)
        elif not failed and unclean[local - 1]:
            failed_ranks.add(name)
    warned = [str(w.message) for w in said if "HydraDDP" in str(w.message)]
    assert len(warned) == len(warned_ranks)
    assert all(sum(name in m for m in warned) == 1 for name in warned_ranks)
    message = str(raised.value) if raised is not None else ""
    for local, proc in children.items():
        name = f"rank {local} (pid {proc.pid})"
        assert (name in message) is (name in failed_ranks)


def test_a_child_rank_waits_no_longer_than_the_bound_on_a_clock_that_has_not_moved():
    """The wait for a child rank after a stage that ended is at most
    `_RANK_EXIT_TIMEOUT`, read off a clock that has not moved since the
    deadline was set, as Windows' monotonic clock (which ticks every
    15.6 ms before Python 3.13) usually has not: ``(t + 60.0) - t`` rounds
    to above 60.0 for some ``t``, such as 4.001.

    Regression: unreleased (#461's CI, Windows on Python 3.12): the wait was
    ``deadline - monotonic()``, a hair past the bound, and the property test
    above failed there now and then."""
    import torch
    from lightning_fabric.plugins.environments import LightningEnvironment
    from pytorch_lightning.accelerators import CPUAccelerator

    import mushin.lightning.launchers as L
    from mushin.lightning import HydraDDP

    assert (4.001 + L._RANK_EXIT_TIMEOUT) - 4.001 > L._RANK_EXIT_TIMEOUT
    reads = []

    def clock():
        # Stopped at 4.001. A loop waiting on it would never end, so a read
        # past a launch's few fails the test instead of hanging it.
        reads.append(None)
        assert len(reads) < 50, "the launch read a stopped clock in a loop"
        return 4.001

    children = []

    def child(local):
        children.append(_Child(4000 + local, 0, False))
        return children[-1]

    with _launched_children(child=child), mock.patch.object(L, "monotonic", clock):
        strategy = HydraDDP(
            accelerator=CPUAccelerator(),
            cluster_environment=LightningEnvironment(),
            parallel_devices=[torch.device("cpu")] * 2,
        )
        strategy._configure_launcher()
        strategy.launcher.launch(lambda: None, trainer=None)
    ((first, *_),) = [proc.waits for proc in children]
    assert 0 < first <= L._RANK_EXIT_TIMEOUT


@settings(deadline=None)
@given(
    entries=st.lists(st.sampled_from(_ENTRY_POINTS), min_size=1, max_size=4),
    devices=st.integers(min_value=2, max_value=4),
    fsdp=st.booleans(),
)
@example(entries=["fit", "test"], devices=2, fsdp=False)  # the reported case
@example(entries=["fit", "validate"], devices=2, fsdp=True)
def test_each_stage_on_one_trainer_starts_its_own_ranks(entries, devices, fsdp):
    """Under `HydraDDP`, each stage a task runs on one Trainer, in any
    sequence of fit, validate, test and predict, starts its own child ranks,
    which run that stage's entry point, and its teardown reaps them before
    the next stage starts others. Under `HydraFSDP`, whose new ranks would
    wait for states a wrapped rank 0 does not send, the first stage does,
    and a later one raises, saying what to do, before it starts any rank.

    Regression: unreleased (found in review): a second stage on one Trainer
    raised Lightning's "The launcher can only create subprocesses once.",
    under either strategy."""
    import itertools

    import torch
    from lightning_fabric.plugins.environments import LightningEnvironment
    from pytorch_lightning.accelerators import CPUAccelerator

    from mushin.lightning import HydraDDP, HydraFSDP

    pids = itertools.count(5000)
    with _launched_children(child=lambda local: _Child(next(pids), 0, False)) as seen:
        # HydraFSDP runs on GPUs (device objects need none): off CUDA it
        # refuses more than one rank.
        kind = "cuda" if fsdp else "cpu"
        strategy = (HydraFSDP if fsdp else HydraDDP)(
            accelerator=CPUAccelerator(),
            cluster_environment=LightningEnvironment(),
            parallel_devices=[torch.device(kind, i) for i in range(devices)],
        )
        strategy._configure_launcher()
        for n, entry in enumerate(entries):
            before = len(seen["children"])
            if fsdp and n:
                with pytest.raises(RuntimeError, match="HydraFSDP runs one stage"):
                    strategy.launcher.launch(_impl(entry), trainer=None)
                strategy.teardown()  # as Lightning tears down a failed stage
                assert len(seen["children"]) == before  # no rank started
                break
            assert strategy.launcher.launch(_impl(entry), trainer=None) == entry
            strategy.teardown()
            started = seen["children"][before:]
            assert len(started) == devices - 1
            assert all(_child_runs(child) == [entry] for child in started)
            assert strategy.launcher.procs == [child["proc"] for child in started]
            assert all(child["proc"].returncode == 0 for child in started)


@contextlib.contextmanager
def _rank_0_store(environment, use_libuv=False):
    """The c10d store rank 0 serves, at ``environment``'s main address and
    port, as a process group's rendezvous would start it: multi-tenant, so
    the server rank 0 holds for its stage (`_hold_main_port`), in this
    process, is this one. Open it where the rendezvous does, once a launch
    has held the port: a port this process already serves at is not one a
    stage can hold, and the launch would move the stage to another.

    Without libuv by default: before torch 2.16, the only kind its Windows
    builds can start, and the kind its rendezvous starts there. TCPStore
    asks for libuv unless told not to, and raises on those builds. From
    2.16, which has only libuv and warns that it ignores the option, none
    is passed (`_libuv_option`)."""
    from datetime import timedelta

    from torch.distributed import TCPStore

    import mushin.lightning.launchers as L

    store = TCPStore(
        environment.main_address,
        environment.main_port,
        None,
        True,
        timedelta(seconds=30),
        wait_for_workers=False,
        multi_tenant=True,
        **L._libuv_option(use_libuv),
    )
    try:
        yield store
    finally:
        del store


@pytest.mark.parametrize("fails", [False, True], ids=["ended", "failed"])
def test_a_stage_ends_on_every_rank_before_its_ranks_are_reaped(fails):
    """On the single-node path a stage ends in order: the strategy's
    teardown meets the other ranks at the closing step (keys in the c10d
    store) while mushin's observer still watches them, takes them back from
    it once every rank has ended the stage (so how long rank 0's own end
    hooks take decides nothing), the stage's end hooks run with them still
    in the group, and only once the stage function has returned does rank 0
    reap them, destroying the group alongside. A stage that failed has no
    such end: no closing step, and the teardown kills the ranks at once
    (its first wait gives none of the bound), reaps them and destroys the
    group.

    Regression: unreleased (found in review): the strategy's teardown,
    which Lightning runs before the end hooks, reaped the ranks, as soon as
    rank 0's own stage was over, and destroyed the group: a slower rank was
    killed mid-stage, one failing late was a warning, and a collective in
    `on_fit_end` met a destroyed group."""
    import torch
    from lightning_fabric.plugins.environments import LightningEnvironment
    from pytorch_lightning.accelerators import CPUAccelerator

    import mushin.lightning.launchers as L
    from mushin.lightning import HydraDDP

    events = []
    children = []

    def child(local):
        children.append(_Child(4300 + local, 0, False))
        return children[-1]

    def state(event, codes=True):
        (watched,) = seen["observed"]
        events.append(
            (event, len(watched))
            + ((tuple(proc.returncode for proc in children),) if codes else ())
        )

    with (
        _launched_children(child=child) as seen,
        mock.patch.object(
            L, "_destroy_launched_process_group", lambda env: state("destroy", False)
        ),
        contextlib.ExitStack() as stack,
    ):
        environment = LightningEnvironment()
        strategy = HydraDDP(
            accelerator=CPUAccelerator(),
            cluster_environment=environment,
            parallel_devices=[torch.device("cpu")] * 3,
        )
        strategy._configure_launcher()
        closing_step = strategy._end_stage_together
        stores = []

        def end_stage_together(ours):
            state("closing step")
            (store,) = stores
            for proc in children:  # as each child does at its own end
                rank = ours._rank_of[proc]
                store.set(L._stage_end_key(ours._stage, rank), "ended")
            closing_step(ours)

        strategy._end_stage_together = end_stage_together

        def _fit_impl():
            # Rank 0's rendezvous opens the group's store as the stage sets
            # up, once the launch has held the stage's port and started the
            # other ranks: from the server held there.
            stores.append(stack.enter_context(_rank_0_store(environment)))
            # The end of Lightning's `_run`: the strategy's teardown, then the
            # stage's end hooks (on_fit_end, teardown(stage)).
            if fails:
                raise ValueError("the stage failed on rank 0")
            strategy.teardown()
            state("end hooks")
            return "fit"

        if fails:
            with pytest.raises(ValueError):
                strategy.launcher.launch(_fit_impl, trainer=None)
            strategy.on_exception(ValueError())  # as Lightning's `_interrupt`
            strategy.teardown()
        else:
            assert strategy.launcher.launch(_fit_impl, trainer=None) == "fit"
            state("returned")
    unreaped = (None, None)
    if fails:
        assert events == [("destroy", 0)]
        assert [proc.waits[0] for proc in children] == [0, 0]
    else:
        assert events == [
            ("closing step", 2, unreaped),  # the observer still watches them
            ("end hooks", 0, unreaped),  # ... and no longer, once it passed
            ("destroy", 0),  # alongside the reap
            ("returned", 0, (0, 0)),
        ]
        assert all(0 < proc.waits[0] <= L._RANK_EXIT_TIMEOUT for proc in children)


@pytest.mark.parametrize(
    ("started_by_rank_0", "fails", "meets"),
    [(True, False, True), (True, True, False), (False, False, False)],
    ids=["rank-0-started-it", "its-stage-failed", "external-launcher"],
)
def test_a_rank_rank_0_started_meets_it_at_the_stages_end(
    started_by_rank_0, fails, meets
):
    """A rank HydraDDP started (its environment says so) meets rank 0 at
    the closing step of a stage it ended normally: it sets its key in the
    c10d store, under its stage, and waits for rank 0's; not one whose
    stage failed (rank 0 kills it), nor one an external launcher (torchrun,
    SLURM) started, which shares its LOCAL_RANK but whose ranks each run
    the whole task. And `_subprocess_call` marks the ranks it starts, with
    the stage they run."""
    import socket
    from datetime import timedelta

    import torch
    from lightning_fabric.plugins.environments import LightningEnvironment
    from pytorch_lightning.accelerators import CPUAccelerator

    import mushin.lightning.launchers as L
    from mushin.lightning import HydraDDP

    with socket.socket() as free:
        free.bind(("127.0.0.1", 0))
        port = free.getsockname()[1]
    with mock.patch.dict(os.environ):
        os.environ.update(
            LOCAL_RANK="1", MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port)
        )
        os.environ.pop(L.CHILD_RANK_ENV, None)
        os.environ[L.STAGE_ENV] = "the-stage"
        if started_by_rank_0:
            os.environ[L.CHILD_RANK_ENV] = "1"
        environment = LightningEnvironment()
        strategy = HydraDDP(
            accelerator=CPUAccelerator(),
            cluster_environment=environment,
            parallel_devices=[torch.device("cpu")] * 2,
        )
        strategy.set_world_ranks()  # global rank 1, started by rank 0
        strategy._configure_launcher()
        assert strategy.launcher is None
        closing_step, met = strategy._end_stage_together, []

        def end_stage_together(ours):
            met.append(ours)
            closing_step(ours)

        strategy._end_stage_together = end_stage_together
        with _rank_0_store(environment) as store:
            store.set(L._stage_end_key("the-stage", 0), "ended")  # rank 0's
            if fails:
                strategy.on_exception(ValueError("this rank's stage failed"))
            strategy.teardown()
            if met:
                # Its key is the last it sends the store, with no reply
                # awaited (rank 0 polls for it): wait for it to land.
                store.wait([L._stage_end_key("the-stage", 1)], timedelta(seconds=30))
        L._MUSHIN_SET_ENV.clear()
        L._EARLIER_ENV.clear()
    assert met == ([None] if meets else [])

    # The marks, in the environment of a rank `_subprocess_call` starts.
    got = {}

    def popen(command, env=None, cwd=None):
        got["env"] = env

    hydra = mock.MagicMock()
    hydra.runtime.output_dir = "/job"
    hydra.runtime.cwd = "/launch"
    hydra.output_subdir = None
    with (
        mock.patch.object(L.subprocess, "Popen", popen),
        mock.patch.object(L, "job_context", lambda: JobContext(hydra)),
        mock.patch.object(L.Path, "exists", lambda self: True),
        mock.patch.object(
            L, "load_from_yaml", lambda path: {"trainer": 1, "module": 2}
        ),
    ):
        L._subprocess_call(1, 5, testing=False, predicting=False, stage="s1")
    assert got["env"][L.CHILD_RANK_ENV] == "5"
    assert got["env"][L.STAGE_ENV] == "s1"


def _child_strategy(monkeypatch, port, timeout=None):
    """A `HydraDDP` strategy as a child rank HydraDDP started holds it:
    global rank 1 of 2, in stage "the-stage", rank 0's store at ``port``."""
    import torch
    from lightning_fabric.plugins.environments import LightningEnvironment
    from pytorch_lightning.accelerators import CPUAccelerator

    import mushin.lightning.launchers as L
    from mushin.lightning import HydraDDP

    monkeypatch.setenv("MASTER_ADDR", "127.0.0.1")
    monkeypatch.setenv("MASTER_PORT", str(port))
    monkeypatch.setenv("LOCAL_RANK", "1")
    monkeypatch.setenv(L.CHILD_RANK_ENV, "1")
    monkeypatch.setenv(L.STAGE_ENV, "the-stage")
    strategy = HydraDDP(
        accelerator=CPUAccelerator(),
        cluster_environment=LightningEnvironment(),
        parallel_devices=[torch.device("cpu")] * 2,
        **({} if timeout is None else {"timeout": timeout}),
    )
    strategy.set_world_ranks()
    return strategy


def _free_port() -> int:
    import socket

    with socket.socket() as free:
        free.bind(("127.0.0.1", 0))
        return free.getsockname()[1]


def test_a_child_waits_for_rank_0s_key_before_it_sets_its_own(monkeypatch):
    """At the closing step a child rank waits for rank 0's key, then sets
    its own: rank 0 may destroy its group, and the store, once it has seen
    every child's key, so the child must be done with the store by then.

    Regression: unreleased (found in review): the child set its key first,
    and a child stalled for a few ms before its wait found the store gone,
    failing a stage that had ended on every rank, after 40-60 s."""
    import mushin.lightning.launchers as L

    calls = []

    class _Store:
        def wait(self, keys, timeout):
            calls.append(("wait", *keys))

        def set(self, key, value):
            calls.append(("set", key))

    monkeypatch.setattr(L, "_store_client", lambda environment, timeout: _Store())
    strategy = _child_strategy(monkeypatch, _free_port())
    strategy._end_stage_together(None)
    assert calls == [
        ("wait", L._stage_end_key("the-stage", 0)),
        ("set", L._stage_end_key("the-stage", 1)),
    ]
    assert strategy._stage_end_set


def test_a_child_reports_its_failure_only_before_it_ends_its_stage(monkeypatch):
    """A child rank's `_ReportStageFailure` connects to rank 0's store with
    a short timeout, and not at all once this rank has set its key at the
    closing step: rank 0 has seen it, may have destroyed the store, and
    learns of a later failure from the rank's exit code.

    Regression: unreleased (found in review): a child whose end hook failed
    after the closing step tried a gone store for 30 s, twice, and rank 0's
    reap waited 40-60 s for it, or killed it at its bound."""
    import types

    import mushin.lightning.launchers as L

    connects = []

    class _Store:
        def set(self, key, value):
            pass

    def store_client(environment, timeout):
        connects.append(timeout)
        return _Store()

    monkeypatch.setattr(L, "_store_client", store_client)
    strategy = _child_strategy(monkeypatch, _free_port())
    trainer = types.SimpleNamespace(strategy=strategy, global_rank=1)
    L._ReportStageFailure().on_exception(trainer, None, ValueError("bad batch"))
    assert connects == [L._CONNECT_TIMEOUT]
    assert L._CONNECT_TIMEOUT.total_seconds() <= 5
    strategy._stage_end_set = True  # as the closing step sets it
    L._ReportStageFailure().on_exception(trainer, None, ValueError("end hook"))
    assert connects == [L._CONNECT_TIMEOUT]


def test_a_childs_connect_gives_up_once_rank_0_has_died(monkeypatch):
    """A child rank connects to rank 0's store, at the closing step, with a
    short timeout, again while rank 0's process lives (here, until the
    store is up), and gives up, raising, once that process has died, rather
    than try for the strategy's ``timeout``.

    Regression: unreleased (found in review): with rank 0 killed, a child
    that reached the closing step tried its store for twice the strategy's
    ``timeout`` (about an hour by default), holding its GPU."""
    import contextlib
    from datetime import timedelta

    from lightning_fabric.plugins.environments import LightningEnvironment

    import mushin.lightning.launchers as L

    # Lives, until the store is up.
    port = _free_port()
    strategy = _child_strategy(monkeypatch, port, timeout=timedelta(seconds=30))
    with contextlib.ExitStack() as stack:
        looks = []

        def lives():
            if not looks:
                store = stack.enter_context(_rank_0_store(LightningEnvironment()))
                store.set(L._stage_end_key("the-stage", 0), "ended")
                stores.append(store)
            looks.append(1)
            return True

        stores = []
        strategy._rank_0_lives = lives
        strategy._end_stage_together(None)
        assert looks  # its first connect failed, and it tried again
        # Its key is the last it sends, with no reply awaited: it lands.
        stores[0].wait([L._stage_end_key("the-stage", 1)], timedelta(seconds=30))

    # Dead: its connect fails, and it does not try again.
    strategy = _child_strategy(monkeypatch, _free_port(), timeout=timedelta(seconds=30))
    strategy._rank_0_lives = lambda: False
    with pytest.raises(RuntimeError, match="rank 0's process, which started this"):
        strategy._end_stage_together(None)


def test_a_child_sees_rank_0s_process_die(tmp_path):
    """The check a child rank makes as it starts (`_rank_0_watch`) says
    when rank 0's process, which started it, has died: on POSIX its parent
    pid changes; on Windows, where it does not (and a venv's python.exe is
    the parent), rank 0's process, by the pid it handed down, has ended.

    The child writes each file the test polls for whole, then moves it into
    place: the test reads a file once it exists, and `write_text` creates
    the file before it writes, so a read in between saw ''."""
    import subprocess
    import sys
    import threading

    import mushin.lightning.launchers as L

    child = (
        "import os, pathlib, sys, time\n"
        "import mushin.lightning.launchers as L\n"
        "lives = L._rank_0_watch()\n"
        "out = pathlib.Path(sys.argv[1])\n"
        "def put(name, text):\n"
        "    tmp = out / (name + '.tmp')\n"
        "    tmp.write_text(text, encoding='utf-8')\n"
        "    os.replace(tmp, out / name)\n"
        # Written before 'ready' exists, so whole by the time it is read.
        "(out / 'pid').write_text(str(os.getpid()), encoding='utf-8')\n"
        "put('ready', str(lives()))\n"
        "end = time.monotonic() + 120\n"
        "while lives() and time.monotonic() < end:\n"
        "    time.sleep(0.1)\n"
        "put('seen', str(not lives()))\n"
    )
    # Rank 0 ends its own process when told to: killed from here, it could
    # be a venv's python.exe, the interpreter's parent, on Windows.
    rank_0 = (
        "import os, pathlib, subprocess, sys, time\n"
        f"env = dict(os.environ, {L.RANK_0_PID_ENV}=str(os.getpid()))\n"
        f"subprocess.Popen([sys.executable, '-c', {child!r}, sys.argv[1]], env=env)\n"
        "end = time.monotonic() + 600\n"
        "while not (pathlib.Path(sys.argv[1]) / 'die').exists():\n"
        "    time.sleep(0.1)\n"
        "    if time.monotonic() > end:\n"
        "        break\n"
        "os._exit(0)\n"
    )
    proc = subprocess.Popen([sys.executable, "-c", rank_0, str(tmp_path)])
    try:
        for _ in range(1200):
            if (tmp_path / "ready").exists() or proc.poll() is not None:
                break
            threading.Event().wait(0.1)
        assert (tmp_path / "ready").read_text(encoding="utf-8") == "True"
        (tmp_path / "die").write_text("now", encoding="utf-8")
        proc.wait(timeout=60)
    finally:
        if proc.poll() is None:
            proc.kill()
        proc.wait()
    try:
        for _ in range(600):
            if (tmp_path / "seen").exists():
                break
            threading.Event().wait(0.1)
        assert (tmp_path / "seen").read_text(encoding="utf-8") == "True"
    finally:
        if not (tmp_path / "seen").exists():
            import signal

            os.kill(int((tmp_path / "pid").read_text(encoding="utf-8")), signal.SIGTERM)


@pytest.mark.parametrize("group_exists", [False, True], ids=["no-group", "group"])
def test_a_child_that_exits_before_the_group_exists_is_said_at_once(
    monkeypatch, group_exists
):
    """When mushin's observer sees a child rank exit before rank 0's process
    group exists, rank 0 says at once that it waits in the group's
    rendezvous until the strategy's ``timeout``, naming it: nothing can
    release it from there sooner.

    Regression: unreleased (found in review): rank 0 waited out the
    `timeout` (30 minutes by default) in silence, where a child failed
    before it joined the group."""
    import warnings
    from datetime import timedelta

    import mushin.lightning.launchers as L

    monkeypatch.setattr(L, "_abort_rank_0_group", lambda: None)
    monkeypatch.setattr(L.distributed, "is_initialized", lambda: group_exists)
    failing = _Child(4701, 1, False)
    failing.returncode = 1
    launcher = _launcher_with(failing)
    launcher._timeout = timedelta(minutes=30)
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        launcher._record_failure(failing, 1)
    said = [str(w.message) for w in seen if "rendezvous" in str(w.message)]
    if group_exists:
        assert said == []
    else:
        assert len(said) == 1
        assert "rank 1 (pid 4701) exited with code 1 before it joined" in said[0]
        assert "`timeout` (1800 s)" in said[0]


def _child_env(monkeypatch, launch, job, output_subdir=None) -> dict:
    """The environment `_subprocess_call` starts a child rank with (Popen
    captured), in a job whose output dir is ``job``, launched from
    ``launch``, with run() changed into the job's dir."""
    import mushin.lightning.launchers as L

    got = {}

    def popen(command, env=None, cwd=None):
        got["env"] = env

    monkeypatch.chdir(job)
    hydra = mock.MagicMock()
    hydra.runtime.output_dir = str(job)
    hydra.runtime.cwd = str(launch)
    hydra.output_subdir = output_subdir
    with (
        mock.patch.object(L.subprocess, "Popen", popen),
        mock.patch.object(L, "job_context", lambda: JobContext(hydra)),
        mock.patch.object(L.Path, "exists", lambda self: True),
        mock.patch.object(
            L, "load_from_yaml", lambda path: {"trainer": 1, "module": 2}
        ),
    ):
        L._subprocess_call(1, 1, testing=False, predicting=False, stage="s1")
    return got["env"]


@pytest.mark.parametrize("pythonpath", [None, os.pathsep.join(["given", "", "given"])])
def test_a_child_rank_gets_rank_0s_sys_path_whole_and_in_order(
    monkeypatch, tmp_path, pythonpath
):
    """A child rank is handed rank 0's sys.path, every entry in rank 0's
    order, a duplicate, a dir under the interpreter's prefix and one whose
    name holds the path separator included, with ``""`` and a relative
    entry resolved against the dir the job was launched from (Hydra's
    ``runtime.cwd``), not the job dir rank 0 is in; a relative entry that
    names nothing there (setuptools' mark for its editable finder's path
    hook) as it is; an entry that is not a string, which imports skip, is
    left out. Its PYTHONPATH is rank 0's, as it is. And rank 0's pid.

    Regression: unreleased (found in review): a module next to the user's
    script, notebook or ``python -c`` could not be imported by a child;
    then the dirs judged the user's went ahead of the child's stdlib (a
    notebook's ``random.py`` shadowed it), a project under the
    interpreter's prefix (``/usr/src/app``) was dropped, and the
    interpreter's own dirs, named through a symlink, reached the PYTHONPATH
    of every Python a rank started."""
    import json
    import sys

    import mushin.lightning.launchers as L

    launch, job, user = tmp_path / "launch", tmp_path / "job", tmp_path / "user"
    for path in (launch / "lib", job, user):
        path.mkdir(parents=True)
    stdlib = os.path.join(sys.base_prefix, "lib", "python3.x")
    project = os.path.join(sys.prefix, "src", "app")
    odd = str(user / f"a{os.pathsep}b")
    hook = "__editable__.a_pkg-1.0.finder.__path_hook__"
    # As IPython orders it: the working dir as "" after the stdlib.
    path = [stdlib, "", project, "lib", str(user), odd, stdlib, hook, Path("x")]
    monkeypatch.setattr(sys, "path", path)
    if pythonpath is None:
        monkeypatch.delenv("PYTHONPATH", raising=False)
    else:
        monkeypatch.setenv("PYTHONPATH", pythonpath)
    env = _child_env(monkeypatch, launch, job)
    assert json.loads(env[L.SYS_PATH_ENV]) == [
        stdlib,
        str(launch),
        project,
        str(launch / "lib"),
        str(user),
        odd,
        stdlib,
        hook,
    ]
    assert env.get("PYTHONPATH") == pythonpath
    assert env[L.RANK_0_PID_ENV] == str(os.getpid())


def test_a_sys_path_too_long_for_a_variable_goes_in_a_file(monkeypatch, tmp_path):
    """Past the length one environment variable holds on every platform,
    rank 0's sys.path goes in a file beside the job's saved config, named by
    what it holds, which the variable names; the next rank's start finds it
    written and leaves it as it is (an earlier rank may be reading it).

    Regression: unreleased (found in review): a long sys.path (a Bazel
    bootstrap's) passed the system's limit on one variable, and no rank
    could start (E2BIG)."""
    import json
    import sys

    import mushin.lightning.launchers as L

    launch, job = tmp_path / "launch", tmp_path / "job"
    (job / ".hydra").mkdir(parents=True)
    (launch / f"dir-{'x' * 40}").mkdir(parents=True)
    monkeypatch.setattr(sys, "path", ["", f"dir-{'x' * 40}"])
    monkeypatch.setattr(L, "_SYS_PATH_ENV_LIMIT", 40)
    file = json.loads(_child_env(monkeypatch, launch, job, ".hydra")[L.SYS_PATH_ENV])
    assert Path(file).parent == job / ".hydra"
    expected = [str(launch), str(launch / f"dir-{'x' * 40}")]
    assert json.loads(Path(file).read_text(encoding="utf-8")) == expected
    Path(file).write_text(json.dumps(expected) + "\n", encoding="utf-8")
    again = _child_env(monkeypatch, launch, job, ".hydra")[L.SYS_PATH_ENV]
    assert json.loads(again) == file
    assert Path(file).read_text(encoding="utf-8").endswith("\n")
    assert sorted(p.name for p in (job / ".hydra").iterdir()) == [Path(file).name]


#: Stands in for `mushin/lightning/_pl_main.py` in a copy of mushin: says
#: what the child's prelude ran it with.
_PL_MAIN_PROBE = """
import json
import sys

import mushin

print("PROBE " + json.dumps([
    sys.path,
    mushin.__file__,
    __name__,
    sys.modules["__main__"].__spec__.name,
    sys.argv[1:],
]))
"""


@pytest.mark.parametrize("form", ["variable", "file"])
def test_a_child_rank_sets_rank_0s_sys_path_before_it_imports_anything(
    monkeypatch, tmp_path, form
):
    """The command a child rank runs sets the sys.path handed on (in the
    variable, or in the file it names) as its own before anything else is
    imported, then runs ``mushin.lightning._pl_main`` by name as
    ``__main__``, with Hydra's arguments: mushin itself comes from the
    first dir of rank 0's sys.path that holds it, here a copy of the
    package (whose ``_pl_main`` says what it ran with), not from where the
    child's own sys.path finds it. The job dir the child runs in is not on
    sys.path while the command imports the stdlib (``-P``): a ``json.py``
    there, say, shadows nothing.

    Regression: unreleased (found in review): the child's own sys.path
    stood until its Python had imported its stdlib, so a notebook's dir
    handed on ahead of it shadowed the stdlib's modules; then the child ran
    ``_pl_main.py`` as a file, which a spawn worker of the rank re-ran, and
    which a mushin without sources lacks."""
    import json
    import shutil
    import sys

    import mushin
    import mushin.lightning.launchers as L

    copy = tmp_path / "rank0"
    shutil.copytree(
        Path(mushin.__file__).parent,
        copy / "mushin",
        ignore=shutil.ignore_patterns("__pycache__"),
    )
    (copy / "mushin" / "lightning" / "_pl_main.py").write_text(
        _PL_MAIN_PROBE, encoding="utf-8"
    )
    # Absolute entries only, which are handed on as they are.
    path = [
        str(copy),
        *(p for p in sys.path if isinstance(p, str) and os.path.isabs(p)),
    ]
    monkeypatch.setattr(sys, "path", path)
    if form == "file":
        monkeypatch.setattr(L, "_SYS_PATH_ENV_LIMIT", 0)
    value = L._sys_path_env(str(tmp_path), str(tmp_path))
    monkeypatch.undo()
    assert isinstance(json.loads(value), str) is (form == "file")
    job = tmp_path / "job"
    job.mkdir()
    for name in ("json", "runpy", "pathlib"):
        (job / f"{name}.py").write_text(
            f"raise ImportError('the job dir's {name}.py')\n", encoding="utf-8"
        )
    done = subprocess.run(
        [sys.executable, "-P", "-c", L._CHILD_PRELUDE, "-cp", "a dir"],
        cwd=job,
        env={**os.environ, L.SYS_PATH_ENV: value},
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=300,
    )
    lines = [x for x in done.stdout.splitlines() if x.startswith("PROBE ")]
    assert lines, done.stdout + done.stderr
    child_path, child_mushin, name, spec, args = json.loads(lines[0][len("PROBE ") :])
    # Rank 0's sys.path, whole and in its order, then only what an import
    # appended after the prelude set it: `torch.distributed.nn.jit.instantiator`
    # appends a temporary dir of its own as it is imported, which importing
    # `mushin.lightning` reaches on Lightning 2.4 with torch 2.8 (the floors).
    assert child_path[: len(path)] == path
    assert str(job) not in child_path[len(path) :]
    assert Path(child_mushin).parent == copy / "mushin"
    assert (name, spec, args) == (
        "__main__",
        "mushin.lightning._pl_main",
        ["-cp", "a dir"],
    )


def _driver_output(done, root: Path) -> str:
    """A driver's stdout and stderr, then each `ERROR_FILE` its sweep (under
    ``root``) recorded, for an assertion's message. Under
    ``on_error="nan"`` a failed cell is only a NaN to the driver, and a
    failed HydraDDP stage only what a rank wrote to stderr; the cell's
    error file holds rank 0's exception, which says how the stage failed:
    a child rank that "exited with code -6 before it ended the stage", or
    one that did not end cleanly after it."""
    errors = [
        f"--- {path.relative_to(root).as_posix()}\n"
        + path.read_text(encoding="utf-8", errors="replace")
        for path in sorted(root.rglob(ERROR_FILE))
    ]
    return "\n".join([done.stdout + done.stderr, *errors])


def test_a_failed_cells_error_follows_a_drivers_output(tmp_path):
    """`_driver_output` puts each error file a sweep under ``root`` holds
    after the driver's output, named by its path there, so a DDP driver
    test that fails shows how the stage failed."""
    cell = tmp_path / "sweep" / "0"
    cell.mkdir(parents=True)
    (cell / ERROR_FILE).write_text(
        "RuntimeError: rank 1 exited with code -6", encoding="utf-8"
    )
    done = subprocess.CompletedProcess([], 0, stdout="out\n", stderr="err\n")
    assert _driver_output(done, tmp_path) == (
        "out\nerr\n\n--- sweep/0/mushin_error.txt\n"
        "RuntimeError: rank 1 exited with code -6"
    )


_FROM_A_PYTHON_C_DRIVER = """
import sys

# As `python -c` has it: the working dir only as "", first. As IPython and a
# notebook's kernel have it ("ipython"): "" after the stdlib, just before the
# first site-packages, so that a file next to the notebook named like a
# stdlib module (`random.py`, `statistics.py` here) shadows nothing.
assert sys.path[0] == "", sys.path[:2]
if sys.argv[1] == "ipython":
    sys.path.remove("")
    sites = [i for i, p in enumerate(sys.path) if "site-packages" in p]
    sys.path.insert(sites[0] if sites else len(sys.path), "")
# A relative entry the user added.
sys.path.append("lib")

import json
import math
from datetime import timedelta

from hydra_zen import builds, make_config
from pytorch_lightning import Trainer

from mushin import multirun
from mushin.lightning import HydraDDP
from mushin.workflows import MultiRunMetricsWorkflow
from usermods_r13 import UserModule


class Predicts(MultiRunMetricsWorkflow):
    @staticmethod
    def task(trainer, module, seed):
        trainer.predict(module)
        return dict(val=float(seed))


trainer = builds(
    Trainer,
    accelerator="cpu",
    devices=2,
    # Above a rank's start and its connect to rank 0's store, which the
    # rendezvous waits for within it (more than 30 s on CI's macOS runners).
    strategy=builds(HydraDDP, timeout=builds(timedelta, seconds=90)),
    logger=False,
    enable_progress_bar=False,
    enable_checkpointing=False,
    limit_predict_batches=2,
    hydra_convert="all",
)
wf = Predicts(make_config(trainer=trainer, module=builds(UserModule)))
wf.run(seed=multirun([1]), working_dir="sweep", on_error="nan")
val = wf.to_xarray()["val"].values.tolist()
print("VAL", json.dumps([None if math.isnan(v) else v for v in val]))
"""

#: The module the driver's config names, next to the driver. In a child
#: rank, it records the PYTHONPATH another Python it starts is given.
_USER_MODULE = """
import os
import subprocess
import sys
from pathlib import Path

from mushin.lightning.launchers import CHILD_RANK_ENV
from mushin.testing.lightning import SimpleLightningModule


class UserModule(SimpleLightningModule):
    def __init__(self):
        import libmods_r13  # through the relative entry

        super().__init__()
        if CHILD_RANK_ENV in os.environ:
            seen = subprocess.run(
                [sys.executable, "-c", "import os; print(os.environ['PYTHONPATH'])"],
                capture_output=True,
                text=True,
                check=True,
            ).stdout.strip()
            Path(os.environ["SEEN_PYTHONPATH"]).write_text(seen, encoding="utf-8")
"""

#: A file named like a stdlib module, which breaks any process that imports
#: it in the stdlib's place.
_SHADOW = "raise ImportError('the stdlib module, shadowed by {name}.py')\n"


@pytest.mark.parametrize("order", ["python -c", "ipython"])
def test_a_child_rank_imports_a_module_next_to_a_python_c_driver(tmp_path, order):
    """A module next to a driver run as ``python -c`` (whose sys.path holds
    the working dir only as ``""``, as IPython and a notebook's kernel do),
    and one from a relative entry the driver added, import in the child
    ranks too, though ``run()`` has changed into the job's dir: both resolve
    against the dir the job was launched from. Where ``""`` comes after the
    stdlib, as IPython puts it, a file next to the driver named like a
    stdlib module shadows nothing in the child either. Another Python a
    child rank starts gets the user's PYTHONPATH, as it is.

    Regression: unreleased (found in review): they resolved against the job
    dir, the child could not import the module, and the cell failed at the
    strategy's ``timeout``; then the driver's dir went ahead of the child's
    stdlib, and a ``random.py`` beside a notebook broke every child rank."""
    import json
    import sys

    (tmp_path / "lib").mkdir()
    (tmp_path / "lib" / "libmods_r13.py").write_text("SCALE = 1\n", encoding="utf-8")
    (tmp_path / "usermods_r13.py").write_text(_USER_MODULE, encoding="utf-8")
    if order == "ipython":
        for name in ("random", "statistics"):
            (tmp_path / f"{name}.py").write_text(
                _SHADOW.format(name=name), encoding="utf-8"
            )
    (tmp_path / "own").mkdir()
    # The user's PYTHONPATH: one dir of their own, after any this process
    # was given (the mushin under test, where it is not the installed one).
    given = [os.environ.get("PYTHONPATH"), str(tmp_path / "own")]
    pythonpath = os.pathsep.join(p for p in given if p)
    seen = tmp_path / "seen_pythonpath.txt"
    done = subprocess.run(
        [sys.executable, "-c", _FROM_A_PYTHON_C_DRIVER, order],
        cwd=tmp_path,
        env={
            **os.environ,
            "PYTHONPATH": pythonpath,
            "SEEN_PYTHONPATH": str(seen),
        },
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=900,
    )
    lines = [line for line in done.stdout.splitlines() if line.startswith("VAL")]
    output = _driver_output(done, tmp_path)
    assert lines, output
    assert json.loads(lines[0][len("VAL ") :]) == [1.0], output
    assert seen.read_text(encoding="utf-8") == pythonpath


#: A sweep of one HydraDDP job on two CPU ranks, predicting with `Module`
#: from the module the command line names (next to this file).
_PREDICTS_ON_TWO_RANKS = """
import importlib
import json
import math
import sys
from datetime import timedelta

from hydra_zen import builds, make_config
from pytorch_lightning import Trainer

from mushin import multirun
from mushin.lightning import HydraDDP
from mushin.workflows import MultiRunMetricsWorkflow


class Predicts(MultiRunMetricsWorkflow):
    @staticmethod
    def task(trainer, module, seed):
        trainer.predict(module)
        return dict(val=float(seed))


# A spawn worker of this process (a DataLoader's) re-runs this file, as
# `__mp_main__`.
if __name__ == "__main__":
    trainer = builds(
        Trainer,
        accelerator="cpu",
        devices=2,
        # Above a rank's start and its connect to rank 0's store, which the
        # rendezvous waits for within it (more than 30 s on CI's macOS
        # runners).
        strategy=builds(HydraDDP, timeout=builds(timedelta, seconds=90)),
        logger=False,
        enable_progress_bar=False,
        enable_checkpointing=False,
        limit_predict_batches=2,
        hydra_convert="all",
    )
    module = importlib.import_module(sys.argv[1]).Module
    wf = Predicts(make_config(trainer=trainer, module=builds(module)))
    wf.run(seed=multirun([1]), working_dir="sweep", on_error="nan")
    val = wf.to_xarray()["val"].values.tolist()
    print("VAL", json.dumps([None if math.isnan(v) else v for v in val]))
"""


def _predicts_on_two_ranks(tmp_path, module, env=None):
    """Run `_PREDICTS_ON_TWO_RANKS` as a file in ``tmp_path``, with
    ``module`` (next to it); return the values its sweep gave."""
    import json
    import sys

    (tmp_path / "predicts_r15.py").write_text(_PREDICTS_ON_TWO_RANKS, encoding="utf-8")
    done = subprocess.run(
        [sys.executable, "predicts_r15.py", module],
        cwd=tmp_path,
        env={**os.environ, **(env or {})},
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=900,
    )
    lines = [line for line in done.stdout.splitlines() if line.startswith("VAL")]
    output = _driver_output(done, tmp_path)
    assert lines, output
    return json.loads(lines[0][len("VAL ") :]), output


#: A module whose setup() puts a dir on sys.path and builds its Dataset from
#: a module there (as code that fetches a dataset's loader does), which its
#: DataLoader's one spawn worker then unpickles.
_ADDS_A_DIR_IN_SETUP = """
import sys
from pathlib import Path

from torch.utils.data import DataLoader

from mushin.testing.lightning import SimpleLightningModule

LATE = str(Path(__file__).with_name("late"))


class Module(SimpleLightningModule):
    def setup(self, stage):
        if LATE not in sys.path:
            sys.path.insert(0, LATE)
        from lateds_r15 import LateDataset

        self._dataset = LateDataset()

    def predict_dataloader(self):
        return DataLoader(
            self._dataset, batch_size=1, num_workers=1, multiprocessing_context="spawn"
        )
"""

_LATE_DATASET = """
import torch
from torch.utils.data import Dataset


class LateDataset(Dataset):
    def __len__(self):
        return 4

    def __getitem__(self, i):
        return torch.randn(32)
"""


def test_a_spawn_worker_of_a_child_rank_keeps_the_ranks_sys_path(tmp_path):
    """A DataLoader's spawn worker (the default start method on macOS and
    Windows) of a child rank gets the rank's sys.path as it is when the
    worker starts, a dir the rank's setup() added included, and unpickles
    the Dataset it builds from a module there.

    Regression: unreleased (found in review): the worker re-ran the child's
    entry point, which set sys.path back to rank 0's at launch, without
    that dir; the worker died, and the stage failed on that rank."""
    (tmp_path / "late").mkdir()
    (tmp_path / "late" / "lateds_r15.py").write_text(_LATE_DATASET, encoding="utf-8")
    (tmp_path / "latemods_r15.py").write_text(_ADDS_A_DIR_IN_SETUP, encoding="utf-8")
    val, out = _predicts_on_two_ranks(tmp_path, "latemods_r15")
    assert val == [1.0], out


#: A module that records, on each rank, the file its mushin came from.
_SAYS_WHICH_MUSHIN = """
import os
from pathlib import Path

import mushin
from mushin.lightning.launchers import CHILD_RANK_ENV
from mushin.testing.lightning import SimpleLightningModule


class Module(SimpleLightningModule):
    def __init__(self):
        super().__init__()
        rank = "child" if CHILD_RANK_ENV in os.environ else "rank0"
        Path(os.environ["MUSHIN_FILES"], rank).write_text(
            mushin.__file__, encoding="utf-8"
        )
"""


def test_a_child_rank_starts_from_a_mushin_without_sources(tmp_path):
    """A mushin installed without its sources (.pyc files only, as some
    frozen or size-trimmed deployments ship it) starts its child ranks, and
    each rank runs that mushin.

    Regression: unreleased (found in review): a child rank ran
    `_pl_main.py` as a file, which such a mushin does not have, so no child
    rank started."""
    import compileall
    import shutil

    import mushin

    copy = tmp_path / "sourceless"
    shutil.copytree(
        Path(mushin.__file__).parent,
        copy / "mushin",
        ignore=shutil.ignore_patterns("__pycache__"),
    )
    # Each module's .pyc where its .py was (as `compileall -b` writes it),
    # the only form of it left.
    assert compileall.compile_dir(copy, legacy=True, quiet=1)
    for source in copy.rglob("*.py"):
        source.unlink()
    files = tmp_path / "files"
    files.mkdir()
    (tmp_path / "whichmushin_r15.py").write_text(_SAYS_WHICH_MUSHIN, encoding="utf-8")
    # Ahead of any mushin this process was given.
    given = [str(copy), os.environ.get("PYTHONPATH")]
    val, out = _predicts_on_two_ranks(
        tmp_path,
        "whichmushin_r15",
        env={
            "PYTHONPATH": os.pathsep.join(p for p in given if p),
            "MUSHIN_FILES": str(files),
        },
    )
    assert val == [1.0], out
    sourceless = copy / "mushin" / "__init__.pyc"
    assert {f.name: Path(f.read_text(encoding="utf-8")) for f in files.iterdir()} == {
        "rank0": sourceless,
        "child": sourceless,
    }, out


#: A sweep of one HydraDDP job on two CPU ranks, whose module (next to the
#: script) logs a line holding `é` and an emoji on every rank, through
#: Hydra's job logging, into the job's log both ranks write; its task logs
#: one more on rank 0, before rank 0 starts the other rank.
_EVERY_RANK_LOGS = """
import locale
import logging
import sys
from datetime import timedelta

from hydra_zen import builds, make_config
from pytorch_lightning import Trainer

from mushin import multirun
from mushin.lightning import HydraDDP
from mushin.workflows import MultiRunMetricsWorkflow
from logsmods_r14 import LogsOnEveryRank


class Predicts(MultiRunMetricsWorkflow):
    @staticmethod
    def task(trainer, module, seed):
        # Before rank 0 starts the other ranks: lost if one of them
        # truncates the job's log as it opens it.
        logging.getLogger("task").info(
            "rank 0, before the ranks start: accent \\u00e9, tip \\U0001f4a1"
        )
        trainer.predict(module)
        return dict(val=float(seed))


trainer = builds(
    Trainer,
    accelerator="cpu",
    devices=2,
    # Above a rank's start and its connect to rank 0's store, which the
    # rendezvous waits for within it (more than 30 s on CI's macOS runners).
    strategy=builds(HydraDDP, timeout=builds(timedelta, seconds=90)),
    logger=False,
    enable_progress_bar=False,
    enable_checkpointing=False,
    limit_predict_batches=2,
    hydra_convert="all",
)
wf = Predicts(make_config(trainer=trainer, module=builds(LogsOnEveryRank)))
wf.run(seed=multirun([1]), working_dir=sys.argv[1])
print("LOCALE", locale.getpreferredencoding(False))
"""

_LOGS_ON_EVERY_RANK = """
import logging

from mushin.testing.lightning import SimpleLightningModule


class LogsOnEveryRank(SimpleLightningModule):
    def on_predict_start(self):
        # One rank at a time, in rank order: a line here is then lost only
        # if a rank truncates the log, whatever becomes of records two
        # ranks write at once (which
        # test_two_ranks_that_log_at_once_lose_no_line_of_the_job_log
        # checks).
        for rank in range(self.trainer.world_size):
            if rank == self.global_rank:
                logging.getLogger("task").info(
                    "rank %d: accent \\u00e9, tip \\U0001f4a1", self.global_rank
                )
            self.trainer.strategy.barrier()
"""


@pytest.mark.parametrize("how", ["-X utf8", "PYTHONUTF8=1"])
def test_every_rank_writes_the_job_log_in_utf8_where_rank_0_does(tmp_path, how):
    """Under a locale whose encoding is not UTF-8 (ASCII, as `C` gives,
    standing in for Windows' code page before Python 3.15), a HydraDDP
    job's log holds the line every rank logs with a character the locale
    lacks, when rank 0 runs in Python's UTF-8 mode: by ``-X utf8``, with no
    PYTHONUTF8, which the ranks it starts then take from it, or by
    ``PYTHONUTF8=1``, which they inherit. No line is dropped with a "---
    Logging error ---" message, and none is lost to a rank that truncates
    the log: rank 0 logs one before it starts the other ranks. The ranks
    log their lines one at a time, so that this checks the encoding and
    truncation alone. (Under `C`, where no PYTHONUTF8 says
    otherwise, Python puts itself in UTF-8 mode, so off Windows the ``-X
    utf8`` case holds without the flag the ranks get too:
    test_a_child_rank_takes_its_utf8_mode_as_the_rule_says pins the flag.)

    Regression: unreleased (found in review): with ``-X utf8``, the job's
    log held rank 0's line only; rank 1, not in UTF-8 mode, dropped its
    own."""
    import sys

    (tmp_path / "logsmods_r14.py").write_text(_LOGS_ON_EVERY_RANK, encoding="utf-8")
    script = tmp_path / "every_rank_logs.py"
    script.write_text(_EVERY_RANK_LOGS, encoding="utf-8")
    flag = how == "-X utf8"
    done = subprocess.run(
        [sys.executable, *(["-X", "utf8"] if flag else []), str(script), "sweep"],
        cwd=tmp_path,
        env={
            **{
                k: v
                for k, v in os.environ.items()
                if not k.startswith("LC_") and k != "PYTHONUTF8"
            },
            "LC_ALL": "C",
            "LANG": "C",
            **({} if flag else {"PYTHONUTF8": "1"}),
            "PYTHONIOENCODING": "utf-8",
        },
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=900,
    )
    assert done.returncode == 0, _driver_output(done, tmp_path)
    assert "locale utf-8" in done.stdout.lower(), done.stdout
    assert "Logging error" not in done.stdout + done.stderr
    log = (tmp_path / "sweep" / "0" / "mushin_workflow.log").read_bytes()
    for rank in ("0, before the ranks start", "0", "1"):
        line = f"rank {rank}: accent é, tip \U0001f4a1"
        assert line in log.decode("utf-8"), log.decode("utf-8", "replace")


#: A module whose ranks each log `_AT_ONCE` lines to the job's log, at the
#: same moment, as soon as the stage has started on both.
_AT_ONCE = 300
_LOGS_AT_ONCE = f"""
import logging

from mushin.testing.lightning import SimpleLightningModule


class Module(SimpleLightningModule):
    def on_predict_start(self):
        # Together from here; then nothing orders the two ranks' records.
        self.trainer.strategy.barrier()
        log = logging.getLogger("task")
        for i in range({_AT_ONCE}):
            log.info("rank %d line %d", self.global_rank, i)
"""


def test_two_ranks_that_log_at_once_lose_no_line_of_the_job_log(tmp_path):
    """Two ranks of a HydraDDP job that log to the job's log at the same
    moment, many lines each, lose none of them: the log holds each line
    once, whole.

    Regression: on Windows, every release before this one (found in
    review): Python appends to a file there by seeking to its end, then
    writing, so two ranks writing at once could write at the same offset,
    and the log kept one of the two lines."""
    import re

    (tmp_path / "logsatonce_r16.py").write_text(_LOGS_AT_ONCE, encoding="utf-8")
    val, out = _predicts_on_two_ranks(tmp_path, "logsatonce_r16")
    assert val == [1.0], out
    log = (tmp_path / "sweep" / "0" / "mushin_workflow.log").read_text(encoding="utf-8")
    got = re.findall(r"^\[[^\]]*\]\[task\]\[INFO\] - (rank \d line \d+)$", log, re.M)
    expected = [f"rank {r} line {i}" for r in (0, 1) for i in range(_AT_ONCE)]
    missing = sorted(set(expected) - set(got))
    assert not missing, f"{len(missing)} lines lost, as {missing[:5]}"
    assert sorted(got) == sorted(expected)
    assert log.count("[task]") == len(expected)


@pytest.mark.parametrize("platform", ["win32", "linux", "darwin"])
def test_each_rank_reopens_its_job_log_to_append_in_one_step_on_windows(
    monkeypatch, tmp_path, platform
):
    """On Windows, a plain ``logging.FileHandler`` on the root logger (the
    job's log, as Hydra's job logging makes it) gets a stream opened to
    append in one step, with its encoding and errors, its own closed; once,
    though a later stage asks again. A handler that is not a file (the
    console) is left alone; one that opens its file itself (a rotating one)
    or has not opened it yet is left as it is, with a warning naming why.
    Elsewhere, where Python appends in one step already, nothing changes."""
    import io
    import logging
    import logging.handlers
    import warnings

    import mushin.lightning.launchers as L

    opened = []

    def open_stream(path, encoding, errors):
        opened.append((path, encoding, errors))
        return open(path, "a", encoding=encoding, errors=errors)

    monkeypatch.setattr(L.sys, "platform", platform)
    monkeypatch.setattr(L, "_append_only_stream", open_stream)
    monkeypatch.setattr(L, "_WARNED_APPEND", set())
    job = logging.FileHandler(tmp_path / "job.log", encoding="utf-8", errors="replace")
    console = logging.StreamHandler(io.StringIO())
    rotating = logging.handlers.RotatingFileHandler(tmp_path / "rotating.log")
    delayed = logging.FileHandler(tmp_path / "delayed.log", delay=True)
    handlers = [console, job, rotating, delayed]
    before = {handler: handler.stream for handler in handlers}
    monkeypatch.setattr(logging.getLogger(), "handlers", list(handlers))
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            L._append_atomically()
            L._append_atomically()  # a later stage's
        after = {handler: handler.stream for handler in handlers}
        job.emit(logging.makeLogRecord({"msg": "accent \u00e9"}))
    finally:
        for handler in handlers:
            handler.close()
    assert (tmp_path / "job.log").read_text(encoding="utf-8") == "accent \u00e9\n"
    for handler in (console, rotating, delayed):
        assert after[handler] is before[handler]
    said = [str(w.message) for w in caught]
    if platform != "win32":
        assert opened == [] and said == []
        assert after[job] is before[job]
        return
    assert opened == [(str(tmp_path / "job.log"), "utf-8", "replace")]
    assert after[job] is not before[job] and before[job].closed
    assert len(said) == 2, said
    assert "RotatingFileHandler" in said[0] and "rotating.log" in said[0]
    assert "has not opened its file yet" in said[1] and "delayed.log" in said[1]


def test_a_log_to_the_null_device_is_left_alone_and_not_warned_of(monkeypatch):
    """A handler on the root logger that writes to the null device keeps no
    line two ranks could lose, so on Windows it is neither reopened nor
    warned of, whatever its class. Regression: pytest puts one of its own
    class on the root logger in every test, so under pytest the first stage
    of each process on Windows warned that `\\\\.\\nul` could lose lines."""
    import logging
    import warnings

    import mushin.lightning.launchers as L

    class ItsOwn(logging.FileHandler):
        pass

    def open_stream(path, encoding, errors):
        raise AssertionError(f"reopened {path}")

    pytests = [
        h
        for h in logging.getLogger().handlers
        if isinstance(h, logging.FileHandler)
        and h.baseFilename == os.path.abspath(os.devnull)
    ]
    assert pytests, "pytest no longer logs to the null device"
    monkeypatch.setattr(L.sys, "platform", "win32")
    monkeypatch.setattr(L, "_append_only_stream", open_stream)
    monkeypatch.setattr(L, "_WARNED_APPEND", set())
    ours = [
        logging.FileHandler(os.devnull),
        logging.FileHandler(os.devnull, delay=True),
        ItsOwn(os.devnull),
    ]
    monkeypatch.setattr(logging.getLogger(), "handlers", [*pytests, *ours])
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            L._append_atomically()
    finally:
        for handler in ours:
            handler.close()
    assert [str(w.message) for w in caught] == []


def test_a_job_log_whose_reopen_fails_is_left_as_it_is(monkeypatch, tmp_path):
    """Where the job's log cannot be reopened to append in one step, its
    handler keeps its own stream, and the stage goes on: a warning, given
    once, says why."""
    import logging
    import warnings

    import mushin.lightning.launchers as L

    def open_stream(path, encoding, errors):
        raise PermissionError(13, "Access is denied")

    monkeypatch.setattr(L.sys, "platform", "win32")
    monkeypatch.setattr(L, "_append_only_stream", open_stream)
    monkeypatch.setattr(L, "_WARNED_APPEND", set())
    job = logging.FileHandler(tmp_path / "job.log", encoding="utf-8")
    own = job.stream
    monkeypatch.setattr(logging.getLogger(), "handlers", [job])
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            L._append_atomically()
            L._append_atomically()
        assert job.stream is own and not own.closed
    finally:
        job.close()
    (said,) = [str(w.message) for w in caught]
    assert "could not be reopened" in said and "Access is denied" in said


def test_a_job_log_that_cannot_flush_keeps_its_stream_and_the_stage_goes_on(
    monkeypatch, tmp_path
):
    """Where the job's log holds a record it cannot write (a full disk), the
    swap's flush raises: the handler keeps its own stream, as logging keeps
    it after a failed write, the stream just opened is closed, not leaked,
    and the stage goes on with a warning, given once. Regression:
    unreleased (found in review of 1e00dfb): the flush's error rose out of
    the reopen, so rank 0 failed the stage before it started any rank."""
    import logging
    import warnings

    import mushin.lightning.launchers as L

    class _Full:
        """A stream whose buffered record cannot be written."""

        closed = False

        def write(self, text):
            return len(text)

        def flush(self):
            raise OSError(28, "No space left on device")

        def close(self):
            self.closed = True

    opened = []

    def open_stream(path, encoding, errors):
        opened.append(open(path, "a", encoding=encoding, errors=errors))
        return opened[-1]

    monkeypatch.setattr(L.sys, "platform", "win32")
    monkeypatch.setattr(L, "_append_only_stream", open_stream)
    monkeypatch.setattr(L, "_WARNED_APPEND", set())
    job = logging.FileHandler(tmp_path / "job.log", encoding="utf-8")
    job.stream.close()
    full = job.stream = _Full()
    monkeypatch.setattr(logging.getLogger(), "handlers", [job])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        L._append_atomically()
        L._append_atomically()
    assert job.stream is full and not full.closed
    assert len(opened) == 2 and all(stream.closed for stream in opened)
    (said,) = [str(w.message) for w in caught]
    assert "flushing its stream raised" in said and "No space left" in said


@pytest.mark.skipif(os.name != "nt", reason="kernel32's CreateFileW")
def test_two_append_only_streams_on_one_file_each_add_to_its_end(tmp_path):
    """On Windows, the stream kernel32 opens to append in one step works as
    a FileHandler's: two on one file (two ranks') each add to its end, in
    the encoding given, after what the file held."""
    import mushin.lightning.launchers as L

    path = tmp_path / "job.log"
    path.write_text("first\n", encoding="utf-8")
    a = L._append_only_stream(str(path), "utf-8", "strict")
    b = L._append_only_stream(str(path), "utf-8", "strict")
    try:
        for stream, line in ((a, "a \u00e9"), (b, "b \u00e9"), (a, "a again")):
            stream.write(line + "\n")
            stream.flush()
    finally:
        a.close()
        b.close()
    lines = path.read_text(encoding="utf-8").splitlines()
    assert lines == ["first", "a \u00e9", "b \u00e9", "a again"]


def test_rank_0_reopens_its_job_log_before_it_starts_a_rank(monkeypatch):
    """Rank 0 reopens its job's log to append in one step (on Windows)
    before it starts any other rank."""
    from lightning_fabric.plugins.environments import LightningEnvironment

    import mushin.lightning.launchers as L

    with _launched_children() as seen:
        started = []
        monkeypatch.setattr(
            L, "_append_atomically", lambda: started.append(len(seen["children"]))
        )
        launcher = L._HydraReattachLauncher(
            cluster_environment=LightningEnvironment(), num_processes=3, num_nodes=1
        )
        launcher.launch(_impl("fit"), trainer=None)
    assert started == [0]
    assert len(seen["children"]) == 2


def test_a_child_rank_reopens_its_job_log_before_it_builds_its_config(monkeypatch):
    """A child rank reopens its job's log to append in one step (on
    Windows) once Hydra has configured its logging, before it builds the
    job's config, which may log too."""
    from mushin.lightning import _pl_main

    calls = []
    monkeypatch.setattr(_pl_main, "_append_atomically", lambda: calls.append("reopen"))
    monkeypatch.setattr(
        _pl_main, "zen", lambda task: lambda cfg: calls.append(("build", cfg))
    )
    _pl_main.main.__wrapped__("cfg")
    assert calls == ["reopen", ("build", "cfg")]


#: Started in a UTF-8 mode, with or without a PYTHONUTF8: sets the one its
#: argv names (or none) in os.environ, as a notebook can once it runs, then
#: starts nothing, but runs the interpreter `_subprocess_call` would start a
#: child rank with (its options, its environment), and prints rank 0's mode
#: and that interpreter's.
_CHILD_UTF8_MODE = """
import json
import os
import subprocess
import sys
from unittest import mock

import mushin.lightning.launchers as L
from mushin._hydra import JobContext

if sys.argv[2]:
    os.environ["PYTHONUTF8"] = sys.argv[2]
got = {}
hydra = mock.MagicMock()
hydra.runtime.output_dir = hydra.runtime.cwd = sys.argv[1]
hydra.output_subdir = None
with (
    mock.patch.object(
        L.subprocess, "Popen", lambda command, env, cwd: got.update(c=command, e=env)
    ),
    mock.patch.object(L, "job_context", lambda: JobContext(hydra)),
    mock.patch.object(L.Path, "exists", lambda self: True),
    mock.patch.object(L, "load_from_yaml", lambda path: {"trainer": 1, "module": 2}),
):
    L._subprocess_call(1, 1, testing=False, predicting=False, stage="s1")
options = got["c"][1 : got["c"].index("-P")]
child = subprocess.run(
    [got["c"][0], *options, "-c", "import sys; print(sys.flags.utf8_mode)"],
    env=got["e"],
    capture_output=True,
    text=True,
    check=True,
)
print("MODES", json.dumps([sys.flags.utf8_mode, int(child.stdout)]))
"""


@pytest.mark.parametrize(
    ("flag", "at_start", "set_later", "modes"),
    [
        ("utf8=0", None, "1", [0, 1]),
        ("utf8=0", None, None, [0, 0]),
        ("utf8", None, None, [1, 1]),
        ("utf8", "0", None, [1, 0]),
    ],
    ids=["set-later", "opted-out", "utf8", "env-decides"],
)
def test_a_child_rank_takes_its_utf8_mode_as_the_rule_says(
    tmp_path, flag, at_start, set_later, modes
):
    """A PYTHONUTF8 in the environment a child rank gets decides its UTF-8
    mode, as it always has: one a notebook sets in os.environ once rank 0
    runs (``set-later``: UTF-8 children of a rank 0 out of the mode), and
    one rank 0 started with, though its ``-X`` flag says the other
    (``env-decides``). Where there is none, the child takes rank 0's mode:
    a rank 0 started ``-X utf8=0`` has children out of it (``opted-out``),
    though the locale, ``C`` here, would put them in it, as Python 3.15's
    default does; one started ``-X utf8``, children in it.

    Regression: unreleased (found in review): the child got ``-X utf8``
    only where rank 0 was in the mode, so a rank 0 started ``-X utf8=0``
    had children in it; then a flag always given outranked a PYTHONUTF8 set
    in os.environ, which reached the children on main."""
    import json
    import sys

    env = {k: v for k, v in os.environ.items() if not k.startswith("LC_")}
    env.pop("PYTHONUTF8", None)
    env.update(LC_ALL="C", LANG="C", **({"PYTHONUTF8": at_start} if at_start else {}))
    done = subprocess.run(
        [sys.executable, "-X", flag, "-c", _CHILD_UTF8_MODE]
        + [str(tmp_path), set_later or ""],
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=300,
    )
    lines = [x for x in done.stdout.splitlines() if x.startswith("MODES ")]
    assert lines, done.stdout + done.stderr
    assert json.loads(lines[0][len("MODES ") :]) == modes


_GROUP_NAME_CONTRACT = """
import os
import socket
import subprocess
import sys
from datetime import timedelta

import torch
import torch.distributed as dist

import mushin.lightning.launchers as L


def free_port():
    with socket.socket() as free:
        free.bind(("127.0.0.1", 0))
        return str(free.getsockname()[1])


os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=free_port())
before = L._group_count()
try:  # rank 1 never joins
    dist.init_process_group("gloo", rank=0, world_size=2, timeout=timedelta(seconds=3))
except Exception as exc:
    print("RAISED", type(exc).__name__, flush=True)
print("FORMED", dist.is_initialized(), flush=True)
print("LEAKED", L._group_count() - before, flush=True)
if sys.argv[1] == "put-back":
    L._put_back_group_count(before)
os.environ["MASTER_PORT"] = free_port()
# How long the next rendezvous may take. With the count put back it must
# form, so this is above a fresh rank's connect to this store, which took
# more than 30 s on CI's macOS runners; left, it never forms, and the time
# runs out whatever it is. Counted from when rank 1 is about to join, not
# from its start: a rank 1 still importing torch would leave no group
# formed either way.
seconds = 90 if sys.argv[1] == "put-back" else 10
rank_1 = subprocess.Popen(
    [
        sys.executable,
        "-c",
        "import torch, torch.distributed as dist; from datetime import timedelta; "
        "print('joining', flush=True); "
        "dist.init_process_group('gloo', rank=1, world_size=2, "
        f"timeout=timedelta(seconds={seconds})); t = torch.ones(1); "
        "dist.all_reduce(t); dist.destroy_process_group()",
    ],
    stdout=subprocess.PIPE,
    text=True,
)
print("RANK 1 IS", rank_1.stdout.readline().strip(), flush=True)
dist.init_process_group("gloo", rank=0, world_size=2, timeout=timedelta(seconds=seconds))
total = torch.ones(1)
dist.all_reduce(total)
print("SUM", total.item(), flush=True)
dist.destroy_process_group()
print("RANK 1", rank_1.wait(timeout=60), flush=True)
"""


@pytest.mark.parametrize("put_back", [True, False], ids=["put-back", "left"])
def test_torch_leaks_a_group_name_on_a_failed_rendezvous(tmp_path, put_back):
    """The contract mushin's group-count reset rests on, over gloo, in a
    process of its own: a rendezvous that fails (rank 1 never joins) forms
    no group but advances torch's count of process groups by one, so the
    process's next group is named apart from a fresh rank's and does not
    form (``left``: rank 0's next init fails at its timeout); with the count
    put back (`_put_back_group_count`), the next group, with a fresh
    process as rank 1, forms and reduces.

    When torch gives the count back itself, ``LEAKED 1`` fails here (in the
    latest-deps job first), and the reset can go."""
    import subprocess
    import sys

    script = tmp_path / "group_name_contract.py"
    script.write_text(_GROUP_NAME_CONTRACT, encoding="utf-8")
    done = subprocess.run(
        [sys.executable, str(script), "put-back" if put_back else "left"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=600,
    )
    out = [line for line in done.stdout.splitlines() if line[:1].isupper()]
    # The rendezvous fails, with torch's error of the platform (no rank 1
    # joined, or rank 0's own connect timed out, as on macOS): no group, and
    # the count advanced by one.
    assert out[0].startswith("RAISED "), done.stdout + done.stderr
    assert out[1:4] == ["FORMED False", "LEAKED 1", "RANK 1 IS joining"], (
        done.stdout + done.stderr
    )
    if put_back:
        assert out[4:] == ["SUM 2.0", "RANK 1 0"], done.stdout + done.stderr
    else:
        assert "SUM 2.0" not in out, done.stdout
        # Rank 0's second init is what failed, not something before it.
        assert "init_process_group" in done.stderr, done.stdout + done.stderr


@pytest.mark.parametrize(
    ("formed", "readable"),
    [(False, True), (True, True), (False, False)],
    ids=["no-group", "group-formed", "count-unreadable"],
)
def test_a_failed_rendezvous_puts_torchs_group_count_back(
    monkeypatch, formed, readable
):
    """When rank 0's process group fails to form (its rendezvous raises),
    the strategy's `setup_environment` sets torch's count of process groups
    back to what it was, and re-raises; not where a group exists (torch
    named it, and destroys it as it should). Where the installed torch has
    no count where mushin reads it, rank 0 says so once and goes on.

    Regression: unreleased (found in review): a sweep run in the driver's
    process whose cell's rank never joined failed every later cell at the
    strategy's `timeout`, its group named apart from its ranks'."""
    import warnings

    import torch
    from lightning_fabric.plugins.environments import LightningEnvironment
    from pytorch_lightning.accelerators import CPUAccelerator
    from pytorch_lightning.strategies import DDPStrategy
    from torch.distributed import DistStoreError, distributed_c10d

    import mushin.lightning.launchers as L
    from mushin.lightning import HydraDDP

    monkeypatch.setattr(distributed_c10d._world, "group_count", 5)
    monkeypatch.setattr(L, "_WARNED_NO_GROUP_COUNT", False)
    group = {"formed": False}
    monkeypatch.setattr(L.distributed, "is_initialized", lambda: group["formed"])
    if not readable:
        monkeypatch.setattr(L, "_group_count", lambda: None)

    def rendezvous_fails(self):
        distributed_c10d._world.group_count += 1  # as init_process_group does
        group["formed"] = formed
        raise DistStoreError("Timed out after 3 seconds waiting for clients.")

    monkeypatch.setattr(DDPStrategy, "setup_environment", rendezvous_fails)
    monkeypatch.delenv("LOCAL_RANK", raising=False)
    strategy = HydraDDP(
        accelerator=CPUAccelerator(),
        cluster_environment=LightningEnvironment(),
        parallel_devices=[torch.device("cpu")] * 2,
    )
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        for _ in range(2):
            group["formed"] = False
            with pytest.raises(DistStoreError, match="waiting for clients"):
                strategy.setup_environment()
    said = [str(w.message) for w in seen if "count of process groups" in str(w.message)]
    if not readable:
        assert len(said) == 1  # once, however many failures
        assert distributed_c10d._world.group_count == 7
    elif formed:
        assert said == [] and distributed_c10d._world.group_count == 7
    else:
        assert said == [] and distributed_c10d._world.group_count == 5


def test_a_child_on_windows_watches_rank_0s_process_through_kernel32(monkeypatch):
    """On Windows a child rank watches rank 0's own process, by the pid
    rank 0 handed down, through kernel32 by ctypes: `OpenProcess` with
    `SYNCHRONIZE`, `WaitForSingleObject(handle, 0)` polled (rank 0 lives
    while it times out; a wait that fails counts as an end, or a child
    could try a store it cannot reach for ever), `CloseHandle` once the
    watch is collected, each
    with its types declared so a 64-bit handle goes through whole. Only the
    plumbing runs here (kernel32 is stood in for); CI's Windows legs run
    the real thing (`test_a_child_sees_rank_0s_process_die`)."""
    import ctypes
    import gc
    from ctypes import wintypes

    import mushin.lightning.launchers as L

    handle = 0x7FFF_DEAD_BEEF  # past 32 bits: a C int would cut it
    calls, kernels, waited = [], [], {"result": 0x102}  # WAIT_TIMEOUT

    class _Function:
        def __init__(self, name, result):
            self.name, self.result = name, result
            self.argtypes = self.restype = None

        def __call__(self, *args):
            calls.append((self.name, *args))
            return self.result(*args)

    class _Kernel32:
        def __init__(self, name, use_last_error=False):
            assert name == "kernel32"
            opened = handle if not kernels else None  # the second: gone
            self.OpenProcess = _Function("OpenProcess", lambda *a: opened)
            self.WaitForSingleObject = _Function(
                "WaitForSingleObject", lambda *a: waited["result"]
            )
            self.CloseHandle = _Function("CloseHandle", lambda *a: 1)
            kernels.append(self)

    monkeypatch.setattr(L.sys, "platform", "win32")
    monkeypatch.setattr(ctypes, "WinDLL", _Kernel32, raising=False)
    monkeypatch.setenv(L.RANK_0_PID_ENV, "4242")
    lives = L._rank_0_watch()
    (kernel32,) = kernels
    assert kernel32.OpenProcess.argtypes == (
        wintypes.DWORD,
        wintypes.BOOL,
        wintypes.DWORD,
    )
    assert kernel32.OpenProcess.restype is wintypes.HANDLE
    assert kernel32.WaitForSingleObject.argtypes == (wintypes.HANDLE, wintypes.DWORD)
    assert kernel32.WaitForSingleObject.restype is wintypes.DWORD
    assert kernel32.CloseHandle.argtypes == (wintypes.HANDLE,)
    assert calls == [("OpenProcess", 0x00100000, False, 4242)]
    assert lives() is True
    waited["result"] = 0xFFFFFFFF  # WAIT_FAILED: it cannot be watched
    assert lives() is False
    waited["result"] = 0  # WAIT_OBJECT_0: rank 0's process has ended
    assert lives() is False
    assert calls[1:] == [("WaitForSingleObject", handle, 0)] * 3
    del lives
    gc.collect()
    assert calls[-1] == ("CloseHandle", handle)

    # A rank 0 already gone: no handle, so it has ended.
    calls.clear()
    assert L._rank_0_watch()() is False
    assert calls == [("OpenProcess", 0x00100000, False, 4242)]


class _Running(_Child):
    """A child rank still in its stage: it ends only when killed."""

    def __init__(self, pid):
        super().__init__(pid, None, False)
        self.killed = False

    def poll(self):
        return self.returncode

    def kill(self):
        self.killed = True
        super().kill()
        self.returncode = -9


def _launcher_with(*children):
    """A launcher whose stage holds ``children`` (their ranks 1, 2, ...)."""
    import threading

    from lightning_fabric.plugins.environments import LightningEnvironment

    import mushin.lightning.launchers as L

    launcher = L._HydraReattachLauncher(
        cluster_environment=LightningEnvironment(),
        num_processes=len(children) + 1,
        num_nodes=1,
    )
    launcher._stage = "the-stage"
    launcher._failed = threading.Event()
    for rank, proc in enumerate(children, start=1):
        launcher.procs.append(proc)
        launcher._in_stage.append(proc)
        launcher._rank_of[proc] = rank
    return launcher


def test_mushins_observer_stops_the_stage_never_this_process(monkeypatch):
    """When a child rank exits with an error mid-stage, mushin's observer
    records which (rank, pid, code), kills the other children, aborts rank
    0's NCCL communicators, and wakes the closing step; it signals no other
    process (Lightning's SIGKILLed rank 0's, the driver). A clean exit, or a
    rank still running, is no failure.

    Regression: unreleased (found in review): Lightning's observer SIGKILLed
    the sweep's driver when a rank failed."""
    import mushin.lightning.launchers as L

    signalled, aborted = [], []
    monkeypatch.setattr(L.os, "kill", lambda pid, sig: signalled.append(pid))
    monkeypatch.setattr(L, "_abort_rank_0_group", lambda: aborted.append(1))
    clean, running = _Child(4401, 0, False), _Running(4402)
    clean.returncode = 0
    launcher = _launcher_with(clean, running)
    observer = L._RankObserver(launcher)
    assert observer.look() is False and launcher._failure is None
    failing = _Child(4403, 1, False)
    failing.returncode = 1
    launcher._in_stage.append(failing)
    launcher._rank_of[failing] = 3
    assert observer.look() is True
    assert launcher._failure == (3, 4403, 1)
    assert running.killed and launcher._failed.is_set()
    assert aborted == [1] and signalled == []


@pytest.mark.parametrize(
    ("backend", "aborted"), [("nccl", True), ("gloo", False)], ids=["nccl", "gloo"]
)
def test_rank_0s_group_is_aborted_over_nccl_only(monkeypatch, backend, aborted):
    """Aborting rank 0's group (so that a collective it waits in raises at
    once) goes through the public `ProcessGroup.abort`, over NCCL; over
    gloo, whose abort interrupts nothing pending, nothing is called."""
    import types

    import mushin.lightning.launchers as L

    calls = []

    class _World:
        def abort(self):
            calls.append("abort")

    # torch.distributed as the launcher sees it, with a group of ``backend``.
    monkeypatch.setattr(
        L,
        "distributed",
        types.SimpleNamespace(
            is_available=lambda: True,
            is_initialized=lambda: True,
            get_backend=lambda *a: backend,
            group=types.SimpleNamespace(WORLD=_World()),
        ),
    )
    L._abort_rank_0_group()
    assert calls == (["abort"] if aborted else [])


@pytest.mark.parametrize("how", ["reported", "exited", "observed", "timed-out"])
def test_rank_0s_closing_step_fails_on_a_rank_that_did_not_end(monkeypatch, how):
    """At the closing step rank 0 sets its key and waits for each child's;
    it fails the stage at once, naming the rank, when one said its stage
    failed (`_ReportStageFailure`), exited without setting its key, or was
    seen failing by mushin's observer, and at the strategy's `timeout` when
    one is still at work."""
    import socket
    from datetime import timedelta

    import torch
    from lightning_fabric.plugins.environments import LightningEnvironment
    from pytorch_lightning.accelerators import CPUAccelerator

    import mushin.lightning.launchers as L
    from mushin.lightning import HydraDDP

    with socket.socket() as free:
        free.bind(("127.0.0.1", 0))
        port = free.getsockname()[1]
    monkeypatch.setenv("MASTER_ADDR", "127.0.0.1")
    monkeypatch.setenv("MASTER_PORT", str(port))
    monkeypatch.delenv("LOCAL_RANK", raising=False)
    environment = LightningEnvironment()
    strategy = HydraDDP(
        accelerator=CPUAccelerator(),
        cluster_environment=environment,
        parallel_devices=[torch.device("cpu")] * 2,
        timeout=timedelta(seconds=1),
    )
    child = _Running(4501)
    launcher = _launcher_with(child)
    with _rank_0_store(environment) as store:
        if how == "reported":
            store.set(L._stage_failed_key("the-stage", 1), "ValueError: bad batch")
            expected = r"rank 1 \(pid 4501\) failed .*ValueError: bad batch"
        elif how == "exited":
            child.returncode = 0  # exited, without ending the stage
            expected = r"rank 1 \(pid 4501\) exited with code 0 before it ended"
        elif how == "observed":
            launcher._failure = (1, 4501, 1)
            expected = r"rank 1 \(pid 4501\) exited with code 1 before it ended"
        else:
            expected = r"rank\(s\) 1 had not ended the stage 1 s after rank 0"
        with pytest.raises(RuntimeError, match=expected):
            strategy._end_stage_together(launcher)
        assert store.check([L._stage_end_key("the-stage", 0)])  # rank 0's key
    assert launcher._in_stage == [child]  # not taken back: the stage failed


@pytest.mark.parametrize(
    ("code", "key_after", "ends"),
    [(0, 0.2, True), (0, 3.0, False), (0, None, False), (1, None, False)],
    ids=["clean-key-soon", "clean-key-late", "clean-no-key", "error-no-key"],
)
def test_rank_0_gives_a_cleanly_exited_childs_key_a_grace(
    monkeypatch, code, key_after, ends
):
    """At the closing step, a child that exited cleanly with its key not yet
    in the store gets a short grace (`_KEY_GRACE`) for it to land: its key
    is the last it sends the store, with no reply awaited, so its process
    can be gone before the store has taken it. A key that lands within the
    grace ends the stage; one that lands later, or never, fails it, naming
    the child. A child that exited with an error gets no grace.

    Regression: unreleased (found in review): rank 0 judged the child by
    one look, and could fail a stage that had ended on every rank where the
    store had not yet taken the child's key."""
    import socket
    import threading

    import torch
    from lightning_fabric.plugins.environments import LightningEnvironment
    from pytorch_lightning.accelerators import CPUAccelerator

    import mushin.lightning.launchers as L
    from mushin.lightning import HydraDDP

    # Far apart from the key's delays, so that load decides nothing.
    monkeypatch.setattr(L, "_KEY_GRACE", 30.0 if ends else 1.0)
    looked, timers = [], []
    key_lands = L._key_lands

    def recording_key_lands(store, key):
        # The child's key lands only once rank 0 has found it exited
        # without it, ``key_after`` seconds into the grace.
        looked.append(key)
        if key_after is not None and not timers:
            timers.append(threading.Timer(key_after, store.set, (key, "ended")))
            timers[0].start()
        return key_lands(store, key)

    monkeypatch.setattr(L, "_key_lands", recording_key_lands)
    with socket.socket() as free:
        free.bind(("127.0.0.1", 0))
        port = free.getsockname()[1]
    monkeypatch.setenv("MASTER_ADDR", "127.0.0.1")
    monkeypatch.setenv("MASTER_PORT", str(port))
    monkeypatch.delenv("LOCAL_RANK", raising=False)
    environment = LightningEnvironment()
    strategy = HydraDDP(
        accelerator=CPUAccelerator(),
        cluster_environment=environment,
        parallel_devices=[torch.device("cpu")] * 2,
    )
    child = _Child(4801, None, False)
    child.returncode = code  # it has exited
    launcher = _launcher_with(child)
    key = L._stage_end_key("the-stage", 1)
    with _rank_0_store(environment):
        try:
            if ends:
                strategy._end_stage_together(launcher)
                assert launcher._in_stage == []  # taken back: the stage ended
            else:
                with pytest.raises(
                    RuntimeError,
                    match=rf"rank 1 \(pid 4801\) exited with code {code} before it "
                    "ended the stage",
                ):
                    strategy._end_stage_together(launcher)
        finally:
            for timer in timers:
                timer.join()
    assert looked == ([] if code else [key])


def test_a_childs_closing_wait_ends_at_once_when_rank_0_dies(tmp_path):
    """A child rank waits for rank 0 at the closing step with no bound, but
    the wait errors at once if rank 0's process, which serves the store,
    dies: the child cannot wait for ever on a rank 0 that is gone.

    The store's process binds a port the system picks (port 0) and says
    which. A port this process picked was bound there only once torch had
    imported, seconds later, and something else on a busy runner could take
    it in between ("Address already in use", #530's macOS 3.14 run)."""
    import subprocess
    import sys
    import threading
    from unittest import mock

    import torch
    from lightning_fabric.plugins.environments import LightningEnvironment
    from pytorch_lightning.accelerators import CPUAccelerator

    import mushin.lightning.launchers as L
    from mushin.lightning import HydraDDP

    ready = tmp_path / "ready"
    server = subprocess.Popen(
        [
            sys.executable,
            "-c",
            "import os, time, pathlib; from datetime import timedelta; "
            "from torch.distributed import TCPStore; "
            "s = TCPStore('127.0.0.1', 0, None, True, timedelta(seconds=60), "
            # Without libuv where torch has another backend, which its Windows
            # builds had alone before 2.16 (`_rank_0_store`).
            f"wait_for_workers=False, **{L._libuv_option(False)!r}); "
            # Written whole, then moved into place: the port is read once the
            # file exists, and a write seen halfway would be a wrong port.
            f"tmp = pathlib.Path({str(ready)!r} + '.tmp'); "
            "tmp.write_text(str(s.port), encoding='utf-8'); "
            f"os.replace(tmp, {str(ready)!r}); "
            "time.sleep(600)",
        ]
    )
    try:
        for _ in range(600):
            if ready.exists() or server.poll() is not None:
                break
            threading.Event().wait(0.1)
        assert ready.exists(), "the store's process did not start"
        port = int(ready.read_text(encoding="utf-8"))
        with mock.patch.dict(os.environ):
            os.environ.update(
                LOCAL_RANK="1",
                MASTER_ADDR="127.0.0.1",
                MASTER_PORT=str(port),
                **{L.CHILD_RANK_ENV: "1", L.STAGE_ENV: "the-stage"},
            )
            strategy = HydraDDP(
                accelerator=CPUAccelerator(),
                cluster_environment=LightningEnvironment(),
                parallel_devices=[torch.device("cpu")] * 2,
            )
            strategy.set_world_ranks()
            # Rank 0's process dies while this rank waits for its key.
            threading.Timer(2.0, server.kill).start()
            # Any error ends the wait: its text is the platform's (a closed
            # or reset connection on Linux and macOS, "Unknown error" on
            # Windows), and nothing reads it. The wait itself has no bound,
            # so returning at all is what shows rank 0's death ended it.
            with pytest.raises(Exception):  # noqa: B017 - any error, as above
                strategy._end_stage_together(None)
    finally:
        if server.poll() is None:
            server.kill()
        server.wait()


def test_rank_0s_group_is_destroyed_alongside_the_reap(monkeypatch):
    """Rank 0's process group is destroyed in a thread of its own, started
    before the reap waits on any child (over NCCL a child's exit can wait in
    its own destroy for rank 0's), and joined within a bound: one still
    running then fails the stage as a stuck rank does.

    Regression: unreleased (found in review): rank 0 destroyed the group
    only once the reap had waited for every child."""
    import threading

    import mushin.lightning.launchers as L

    started, release = threading.Event(), threading.Event()
    seen_at_wait = []

    # Neither wait below may end on a clock: on the Windows nightly, under
    # load, a 30 s bound on the destroy's ran out before the reap looked,
    # so the destroy had returned and nothing was named (#543). The destroy
    # ends only when the test releases it (the `finally` below always does);
    # the child's wait returns as soon as the destroy has begun, and its
    # bound only keeps a regression from hanging the run.
    class _ExitsOnceRank0Destroys(_Child):
        def wait(self, timeout=None):
            seen_at_wait.append(started.wait(120))
            self.code = 0
            return super().wait(timeout)

    def destroy(environment):
        started.set()
        release.wait()

    monkeypatch.setattr(L, "_destroy_launched_process_group", destroy)
    launcher = _launcher_with(_ExitsOnceRank0Destroys(4601, None, False))
    release.set()
    launcher._reap_children(at_once=False)  # returns: the stage ended cleanly
    assert seen_at_wait == [True]

    # A destroy that does not finish within the bound is named.
    started.clear()
    release.clear()
    monkeypatch.setattr(L, "_DESTROY_TIMEOUT", 0.2)
    launcher = _launcher_with(_ExitsOnceRank0Destroys(4602, None, False))
    try:
        with pytest.raises(RuntimeError, match="still being destroyed"):
            launcher._reap_children(at_once=False)
    finally:
        release.set()


def test_a_child_says_its_stage_failed_before_any_other_callback(monkeypatch):
    """`_pl_main` puts `_ReportStageFailure` first among a child rank's
    callbacks, and on the stage's failure it sets the rank's failed key in
    the c10d store to its error, under the stage, for rank 0's closing step
    to see, before any other callback's `on_exception` (one can wait in a
    barrier rank 0 is not in)."""
    import socket
    from unittest import mock

    from lightning_fabric.plugins.environments import LightningEnvironment

    import mushin.lightning.launchers as L
    from mushin.lightning._pl_main import task

    trainer = mock.MagicMock()
    trainer.callbacks = [object()]
    task(trainer, object(), datamodule=None)
    assert isinstance(trainer.callbacks[0], L._ReportStageFailure)

    with socket.socket() as free:
        free.bind(("127.0.0.1", 0))
        port = free.getsockname()[1]
    monkeypatch.setenv("MASTER_ADDR", "127.0.0.1")
    monkeypatch.setenv("MASTER_PORT", str(port))
    monkeypatch.setenv(L.STAGE_ENV, "the-stage")
    environment = LightningEnvironment()
    trainer = mock.MagicMock()
    trainer.strategy.cluster_environment = environment
    trainer.global_rank = 1
    with _rank_0_store(environment) as store:
        L._ReportStageFailure().on_exception(trainer, None, ValueError("bad batch"))
        key = L._stage_failed_key("the-stage", 1)
        assert store.get(key).decode() == "ValueError: bad batch"


def _build_has_libuv() -> bool:
    """Whether the installed torch can start a c10d store server on libuv
    (its Windows builds cannot)."""
    from datetime import timedelta

    from torch.distributed import DistStoreError, TCPStore

    try:
        store = TCPStore(
            "127.0.0.1",
            0,
            None,
            True,
            timedelta(seconds=10),
            wait_for_workers=False,
            use_libuv=True,
        )
    except DistStoreError:
        return False
    return bool(store.libuvBackend)


@pytest.mark.parametrize("libuv_server", [False, True], ids=["server", "libuv-server"])
def test_the_closing_step_opens_its_store_as_a_build_without_libuv_can(
    monkeypatch, libuv_server
):
    """The ranks' store clients (rank 0's closing step, a child's, and a
    child's report that its stage failed) are opened as a torch built
    without libuv, as its Windows builds are, can open them: without
    libuv, which a client does not need, whichever kind of server the
    process group's rendezvous started.

    Regression: unreleased (found on CI's Windows legs): the clients took
    TCPStore's default, `use_libuv=True`, and on Windows every stage of a
    HydraDDP or HydraFSDP run failed with "use_libuv was requested but
    PyTorch was built without libuv support"."""
    import socket
    from datetime import timedelta
    from unittest import mock

    import torch
    from lightning_fabric.plugins.environments import LightningEnvironment
    from pytorch_lightning.accelerators import CPUAccelerator
    from torch.distributed import DistStoreError

    import mushin.lightning.launchers as L
    from mushin.lightning import HydraDDP

    if L._libuv_only():
        pytest.skip(
            "from torch 2.16 every build has libuv, the store's only backend, "
            "and the clients take its default"
        )
    if libuv_server and not _build_has_libuv():
        pytest.skip("this torch build cannot serve a store on libuv")
    with socket.socket() as free:
        free.bind(("127.0.0.1", 0))
        port = free.getsockname()[1]
    monkeypatch.setenv("MASTER_ADDR", "127.0.0.1")
    monkeypatch.setenv("MASTER_PORT", str(port))
    monkeypatch.delenv("LOCAL_RANK", raising=False)
    monkeypatch.delenv(L.CHILD_RANK_ENV, raising=False)
    environment = LightningEnvironment()
    real = torch.distributed.TCPStore

    def built_without_libuv(*args, use_libuv=True, **kwargs):
        # What TCPStore does on such a build, server or client, when asked
        # for libuv (its default): it raises, naming USE_LIBUV.
        if use_libuv:
            raise DistStoreError(
                "use_libuv was requested but PyTorch was built without libuv "
                "support, run with USE_LIBUV=0 to disable it."
            )
        return real(*args, use_libuv=False, **kwargs)

    with _rank_0_store(environment, use_libuv=libuv_server) as store:
        monkeypatch.setattr(L.distributed, "TCPStore", built_without_libuv)

        # Rank 0's closing step: the child has ended the stage.
        strategy = HydraDDP(
            accelerator=CPUAccelerator(),
            cluster_environment=environment,
            parallel_devices=[torch.device("cpu")] * 2,
        )
        launcher = _launcher_with(_Running(4601))
        store.set(L._stage_end_key("the-stage", 1), "ended")
        strategy._end_stage_together(launcher)
        assert store.check([L._stage_end_key("the-stage", 0)])

        # A child's closing step: rank 0 has ended the stage.
        monkeypatch.setenv("LOCAL_RANK", "1")
        monkeypatch.setenv(L.CHILD_RANK_ENV, "1")
        monkeypatch.setenv(L.STAGE_ENV, "a-child-stage")
        child = HydraDDP(
            accelerator=CPUAccelerator(),
            cluster_environment=LightningEnvironment(),
            parallel_devices=[torch.device("cpu")] * 2,
        )
        child.set_world_ranks()
        store.set(L._stage_end_key("a-child-stage", 0), "ended")
        child._end_stage_together(None)
        # Its key is the last it sends, with no reply awaited: it lands.
        store.wait([L._stage_end_key("a-child-stage", 1)], timedelta(seconds=30))

        # A child's report that its stage failed.
        trainer = mock.MagicMock()
        trainer.strategy.cluster_environment = environment
        trainer.global_rank = 1
        L._ReportStageFailure().on_exception(trainer, None, ValueError("bad batch"))
        key = L._stage_failed_key("a-child-stage", 1)
        assert store.get(key).decode() == "ValueError: bad batch"  # waits for it


@pytest.mark.parametrize(
    ("given", "on_disk", "absolute"),
    [
        ("ckpts/a.ckpt", True, True),
        (Path("ckpts/a.ckpt"), True, True),
        ("ckpts/missing.ckpt", False, False),
        ("s3://bucket/a.ckpt", False, False),
        ("best", True, True),  # resolves to a relative path, here on disk
        ("best", False, False),
    ],
)
def test_a_relative_checkpoint_goes_absolute_only_where_it_exists(
    tmp_path, monkeypatch, given, on_disk, absolute
):
    """A relative checkpoint path rank 0's stage restores, given or resolved
    ("best" under a relative `default_root_dir`), is handed to the other
    ranks made absolute where it names a file that exists from rank 0's
    working directory, and as given where it does not (a URL, a missing
    file: rank 0's Lightning reports it).

    Regression: unreleased (found in review): it went as written, so a
    child rank looked for it in the job's output dir and failed."""
    from pytorch_lightning import Trainer
    from pytorch_lightning.callbacks import ModelCheckpoint
    from pytorch_lightning.trainer.states import TrainerFn

    import mushin.lightning.launchers as L
    from mushin.testing.lightning import SimpleLightningModule

    monkeypatch.chdir(tmp_path)
    if on_disk:
        Path("ckpts").mkdir()
        Path("ckpts/a.ckpt").write_bytes(b"")
    saved = ModelCheckpoint(dirpath="ckpts")
    saved.best_model_path = "ckpts/a.ckpt" if on_disk else "ckpts/missing.ckpt"
    trainer = Trainer(
        accelerator="cpu",
        devices=1,
        callbacks=[saved],
        logger=False,
        enable_progress_bar=False,
    )
    trainer.strategy._lightning_module = SimpleLightningModule()
    trainer.state.fn = TrainerFn.TESTING

    def _test_impl(model=None, dataloaders=None, ckpt_path=None, weights_only=None):
        pass

    got, _ = L._stage_checkpoint(trainer, _test_impl, (None, None, given), {})
    names = saved.best_model_path if given == "best" else given
    if absolute:
        assert got == str(tmp_path / names)
    else:
        assert got == names


# A checkpoint file's name: Lightning's own hold `=`; any may hold a quote,
# a space or `${`, which an override would hand OmegaConf as an
# interpolation.
_CKPT_NAMES = st.text(
    st.sampled_from(string.ascii_letters + string.digits + "=-_. '\"${}"),
    min_size=1,
    max_size=12,
).filter(lambda name: name.strip(". ") and "/" not in name)


@_PER_EXAMPLE_DIRS
@given(
    entry=st.sampled_from(_ENTRY_POINTS),
    given_path=st.one_of(
        st.sampled_from(["best", "last", None]),
        _CKPT_NAMES.map(lambda n: ("path", n)),
        _CKPT_NAMES.map(lambda n: ("Path", n)),
    ),
    model_given=st.booleans(),
    weights_only=st.sampled_from([None, True, False]),
    fsdp=st.booleans(),
)
@example(
    entry="test", given_path="best", model_given=False, weights_only=None, fsdp=False
)
@example(entry="fit", given_path="last", model_given=True, weights_only=None, fsdp=True)
@example(entry="fit", given_path=("path", "epoch=0-step=2.ckpt"), model_given=True,
         weights_only=False, fsdp=False)  # fmt: skip
def test_every_child_rank_gets_the_checkpoint_rank_0_restores(
    tmp_path, entry, given_path, model_given, weights_only, fsdp
):
    """Whatever checkpoint a stage is given (`ckpt_path` "best", "last", a
    path as text or a Path, or none, with or without a module), under
    HydraDDP or HydraFSDP, each child rank the launcher starts gets the one
    Lightning resolves for that stage on rank 0, from rank 0's Trainer
    ("best" its checkpoint callback's best model, "last" the newest last
    checkpoint, none the best model when no module was passed), and the
    stage's `weights_only` where the Trainer takes one.

    Regression: unreleased (found in review): the child ranks ran their
    stage with no checkpoint, so a resumed fit restored its loops and
    optimizers on rank 0 alone, and FSDP's restore, which follows its
    wrap, through collectives, had rank 0 enter them alone."""
    import inspect

    import torch
    from lightning_fabric.plugins.environments import LightningEnvironment
    from pytorch_lightning import Trainer
    from pytorch_lightning.accelerators import CPUAccelerator
    from pytorch_lightning.callbacks import ModelCheckpoint
    from pytorch_lightning.trainer.states import TrainerFn

    from mushin.lightning import HydraDDP, HydraFSDP
    from mushin.testing.lightning import SimpleLightningModule

    root = _fresh(tmp_path)
    saved = ModelCheckpoint(dirpath=root / "ckpts")
    (root / "ckpts").mkdir()
    (root / "ckpts" / "last.ckpt").write_bytes(b"")
    saved.best_model_path = str(root / "ckpts" / "epoch=3-step=8.ckpt")
    # Rank 0's Trainer, whose state resolves the stage's checkpoint.
    trainer = Trainer(
        accelerator="cpu",
        devices=1,
        callbacks=[saved],
        logger=False,
        enable_progress_bar=False,
    )
    trainer.strategy._lightning_module = SimpleLightningModule()  # as a fit leaves
    trainer.state.fn = TrainerFn(
        {"fit": "fit", "validate": "validate", "test": "test", "predict": "predict"}[
            entry
        ]
    )
    model_given = model_given or entry == "fit"  # fit takes a module
    if isinstance(given_path, tuple):
        kind, name = given_path
        given_path = (str if kind == "path" else Path)(root / name)
    # The stage as Lightning calls it: its own signature, arguments by position.
    signature = inspect.signature(getattr(trainer, f"_{entry}_impl"))
    takes = dict(
        model=SimpleLightningModule() if model_given else None,
        ckpt_path=given_path,
        weights_only=weights_only,
    )
    args = [takes.get(name, p.default) for name, p in signature.parameters.items()]

    def stage(*args):
        return entry

    stage.__name__ = f"_{entry}_impl"
    stage.__signature__ = signature

    if given_path is None and not model_given or given_path == "best":
        expected = saved.best_model_path
    elif given_path == "last":
        expected = os.path.normpath(root / "ckpts" / "last.ckpt")
    else:
        expected = given_path
    with _launched_children(child=lambda local: _Child(4100 + local, 0, False)) as seen:
        strategy = (HydraFSDP if fsdp else HydraDDP)(
            accelerator=CPUAccelerator(),
            cluster_environment=LightningEnvironment(),
            parallel_devices=[
                torch.device("cuda" if fsdp else "cpu", i) for i in range(2)
            ],
        )
        strategy._configure_launcher()
        assert strategy.launcher.launch(stage, *args, trainer=trainer) == entry
        strategy.teardown()
    (child,) = seen["children"]
    assert child["ckpt_path"] == expected
    taken = "weights_only" in signature.parameters
    assert child["weights_only"] is (weights_only if taken else None)


@given(
    raw=st.one_of(
        st.none(),
        st.floats(allow_nan=False, allow_infinity=False).map(repr),
        _ENV_TEXT,
    )
)
@example(raw=None)
@example(raw="0")
@example(raw="-3")
def test_the_rank_stagger_is_a_fixed_tunable_delay(raw):
    """The delay between child ranks is a function of
    ``MUSHIN_DDP_LAUNCH_DELAY`` alone: the number it names (clamped at 0) when
    it names a finite one, else the 1 s default; the same on every read.

    Regression: 0.9.0 (5cb4062, #111): each child rank waited a random 1 to
    5 s, which no setting could shorten."""
    from mushin.lightning.launchers import _interrank_delay

    with mock.patch.dict(os.environ):
        os.environ.pop("MUSHIN_DDP_LAUNCH_DELAY", None)
        if raw is not None:
            os.environ["MUSHIN_DDP_LAUNCH_DELAY"] = raw
        reads = [_interrank_delay() for _ in range(3)]
    try:
        named = float(raw) if raw is not None else None
    except ValueError:
        named = None
    if named is None:
        expected = 1.0
    elif math.isnan(named):
        expected = 0.0  # `max(0.0, nan)`: a NaN delay waits nothing
    else:
        expected = max(0.0, named)
    assert reads == [expected] * 3


# Characters a Windows file name may hold (none of `<>:"/\|?*`), less `$`,
# which OmegaConf would read as the start of an interpolation.
_WINDOWS_NAME_CHARS = string.ascii_letters + string.digits + " -_.=,'()[]{}+!@#%&;~`"
_WINDOWS_PATHS = st.builds(
    lambda drive, parts: PureWindowsPath(f"{drive}:\\", *parts),
    st.sampled_from("CDZ"),
    st.lists(
        st.text(_WINDOWS_NAME_CHARS, min_size=1, max_size=10).filter(str.strip),
        min_size=1,
        max_size=4,
    ),
)


@given(
    path=st.one_of(
        _WINDOWS_PATHS, _WINDOWS_PATHS.map(lambda p: PurePosixPath(p.as_posix()))
    )
)
@example(path=PureWindowsPath(r"C:\Users\me\out"))
@example(path=PureWindowsPath(r"C:\runs\lr=0.1, it's"))
def test_a_relaunched_ranks_run_dir_reads_back_as_the_jobs_dir(path):
    """The ``hydra.run.dir`` a child rank is relaunched with, read back by
    Hydra's override parser and then by OmegaConf, is the job's dir with
    forward slashes, for any Windows path (and its POSIX form).

    Regression: 0.9.0 (5cb4062, #111): the override held the raw Windows
    path, whose backslashes Hydra's quoted grammar reads as escapes."""
    from hydra.core.override_parser.overrides_parser import OverridesParser
    from omegaconf import OmegaConf

    from mushin.lightning.launchers import _hydra_run_dir_override

    override = f"hydra.run.dir={_hydra_run_dir_override(path)}"
    read = OverridesParser.create().parse_overrides([override])[0].value()
    assert read == path.as_posix()
    assert OmegaConf.create({"d": read}).d == path.as_posix()


# --- MetricsCallback -----------------------------------------------------------

_ROUNDS = st.lists(
    st.dictionaries(
        st.sampled_from(["loss", "acc", "f1", "epoch", "val/x"]),
        st.one_of(
            st.floats(allow_nan=False, allow_infinity=False, width=32),
            st.integers(min_value=-(10**6), max_value=10**6),
        ),
        max_size=4,
    ),
    min_size=1,
    max_size=6,
)


@given(rounds=_ROUNDS, tensors=st.booleans(), with_epoch=st.booleans())
# The reported case: a metric logged only from the second round on.
@example(
    rounds=[{"loss": 1.0}, {"loss": 0.5, "acc": 0.9}], tensors=False, with_epoch=True
)
def test_every_metric_series_stays_aligned_to_the_rounds(rounds, tensors, with_epoch):
    """After any sequence of rounds, each logging any subset of metrics,
    every series `MetricsCallback` keeps has one entry per round: the
    round's value, or NaN where it logged none; with the epoch axis, the
    ``epoch`` series is the callback's own, whatever a user metric of that
    name says.

    Regression: 0.4.0 (cf10162, #49): a metric absent from a round was not
    padded, so the series fell out of step with the epoch axis and
    `list index == epoch` no longer held."""
    _assert_aligned(rounds, tensors, with_epoch)


@given(
    empty=st.integers(min_value=1, max_value=3),
    rounds=_ROUNDS.filter(lambda rs: rs[0]),
)
@example(empty=1, rounds=[{"loss": 0.0}])
def test_a_test_round_that_logs_nothing_still_counts(empty, rounds):
    """Off the epoch axis too (test rounds), a round that logs no metric is
    a round: the series that start later are backfilled with NaN for it.

    Regression: none released; found by this property (cf10162, #49,
    aligned the series to the rounds, but counted the rounds from the series
    kept, so a round that logged nothing before the first metric left no
    trace)."""
    _assert_aligned([{}] * empty + rounds, False, False)


def _assert_aligned(rounds, tensors, with_epoch):
    import torch

    from mushin.lightning import MetricsCallback

    callback = MetricsCallback()
    # The fit's series carry the epoch axis, the test's do not.
    stage = "fit" if with_epoch else "test"
    for epoch, metrics in enumerate(rounds):
        logged = {
            k: torch.tensor(float(v)) if tensors else v for k, v in metrics.items()
        }
        stored = callback._record(stage, logged, epoch if with_epoch else None)
    names = {k for r in rounds for k in r if not (with_epoch and k == "epoch")}
    assert set(stored) == names | ({"epoch"} if with_epoch else set())
    for name, series in stored.items():
        assert len(series) == len(rounds)
        for epoch, (value, metrics) in enumerate(zip(series, rounds)):
            if with_epoch and name == "epoch":
                assert value == epoch
            elif name in metrics:
                assert value == pytest.approx(float(metrics[name]), nan_ok=False)
            else:
                assert math.isnan(value)


# --- loading experiments and checkpoints ---------------------------------------


@st.composite
def _experiment_dirs(draw):
    """A multirun's job dirs (Hydra's numbered ones, or a nested custom
    subdir), each with a `.hydra/config.yaml`, some with the DDP child
    ranks' own config dirs beside it."""
    nested = draw(st.booleans())
    n = draw(st.integers(min_value=1, max_value=4))
    jobs = [f"a_{i}/b_{i % 2}" if nested else str(i) for i in range(n)]
    ranks = draw(
        st.lists(st.integers(min_value=0, max_value=3), min_size=n, max_size=n)
    )
    return list(zip(jobs, ranks))


@_PER_EXAMPLE_DIRS
@given(layout=_experiment_dirs())
@example(layout=[("0", 1), ("1", 1)])  # DDP jobs of two ranks each
def test_each_job_loads_with_its_own_dir_and_config(tmp_path, layout):
    """`load_experiment` over a multirun returns one experiment per job dir,
    each naming that job's own dir and holding that job's own config, however
    many DDP child ranks wrote their configs beside it.

    Regression: 0.4.0 (cf10162, #49): a job with child ranks' configs loaded
    with cfg=None, and every job was labeled with the shared sweep root."""
    import yaml

    from mushin._utils import load_experiment

    root = _fresh(tmp_path)
    for i, (job, ranks) in enumerate(layout):
        hydra = root / job / ".hydra"
        hydra.mkdir(parents=True)
        (hydra / "config.yaml").write_text(yaml.safe_dump({"job": i, "lr": i / 10}))
        for rank in range(1, ranks + 1):
            child = root / job / f".pl_hydra_rank_{rank}"
            child.mkdir()
            (child / "config.yaml").write_text(yaml.safe_dump({"rank": rank}))
    loaded = load_experiment(root)
    exps = loaded if isinstance(loaded, list) else [loaded]
    by_dir = {Path(e.working_dir): e for e in exps}
    assert set(by_dir) == {(root / job).absolute() for job, _ in layout}
    for i, (job, _) in enumerate(layout):
        cfg = by_dir[(root / job).absolute()].cfg
        assert cfg is not None and cfg.job == i


@_PER_EXAMPLE_DIRS
@given(
    keys=st.sets(
        st.text(string.ascii_letters + "._", min_size=1, max_size=8), max_size=4
    ),
    wanted=st.text(string.ascii_letters + "._", min_size=1, max_size=8),
    attr=st.text(string.ascii_lowercase, min_size=1, max_size=8).map(
        lambda s: f"no_{s}"
    ),
)
@example(keys={"state_dict"}, wanted="model", attr="no_backbone")
def test_a_checkpoint_that_cannot_be_loaded_says_why(tmp_path, keys, wanted, attr):
    """Loading weights under a key the checkpoint lacks raises a `KeyError`
    that names every key it has; into an attribute the model lacks, an
    `AttributeError` naming it; from an experiment dir that does not exist,
    a `FileNotFoundError`: never a bare assert, which `python -O` strips.

    Regression: 0.9.0 (78e8386, #109): each was a bare `assert`, so the
    error said nothing, and under `-O` the load went on to fail elsewhere."""
    import torch

    from mushin._utils import load_experiment, load_from_checkpoint

    keys = keys - {wanted}
    path = _fresh(tmp_path) / "weights.ckpt"
    torch.save({k: {"w": torch.zeros(1)} for k in keys}, path)
    model = torch.nn.Module()
    with pytest.raises(KeyError) as missing:
        load_from_checkpoint(model, ckpt=path, weights_key=wanted)
    for key in keys:
        assert repr(key) in str(missing.value)
    torch.save({}, path)
    with pytest.raises(AttributeError, match=attr):
        load_from_checkpoint(model, ckpt=path, model_attr=attr)
    with pytest.raises(FileNotFoundError):
        load_experiment(path.parent / "no-such-dir")
