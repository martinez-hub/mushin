# Copyright 2023, MASSACHUSETTS INSTITUTE OF TECHNOLOGY
# SPDX-License-Identifier: MIT
"""Unit tests for HydraDDP launcher helpers that don't need GPUs."""

import os
import sys
from contextlib import nullcontext
from pathlib import Path

import pytest

from mushin._hydra import VERSION_BASE_DEFAULT, version_base_kwargs
from mushin.lightning import launchers
from mushin.lightning.launchers import _set_env, _setup_environment, _teardown

# Each test here runs Hydra's own launch, or a child rank's entry point, in
# this process: Hydra configures logging and puts nothing back.
pytestmark = pytest.mark.usefixtures("logging_put_back")


@pytest.fixture(autouse=True)
def _environment_restored():
    """A launch exports the DDP variables into os.environ (`_set_env`), and
    several tests here launch without tearing down: restore the environment
    after each, so no LOCAL_RANK leaks into a later test (with it set,
    Lightning's environment leaves the ranks to an external launcher)."""
    from unittest import mock

    with mock.patch.dict(os.environ):
        yield
    launchers._MUSHIN_SET_ENV.clear()
    launchers._EARLIER_ENV.clear()


class _ExitedRank:
    """Stands in for a child rank's Popen: one that has exited cleanly,
    which the launch reaps once its stage returns."""

    pid = 0
    returncode = 0

    def wait(self, timeout=None):
        return 0

    def poll(self):
        return 0

    def kill(self):
        pass


def test_teardown_clears_only_mushin_set_vars(monkeypatch):
    # scheduler-owned vars present but NOT set by mushin -> must be preserved
    monkeypatch.setenv("MASTER_ADDR", "scheduler-host")
    monkeypatch.setenv("WORLD_SIZE", "8")
    launchers._MUSHIN_SET_ENV.clear()

    # mushin sets a couple of its own
    _set_env("LOCAL_RANK", "1")
    _set_env("NODE_RANK", "0")

    _teardown()

    assert "LOCAL_RANK" not in os.environ  # mushin-set -> cleared
    assert "NODE_RANK" not in os.environ
    assert os.environ["MASTER_ADDR"] == "scheduler-host"  # scheduler-owned -> kept
    assert os.environ["WORLD_SIZE"] == "8"
    assert launchers._MUSHIN_SET_ENV == set()  # tracking reset

    # With nothing mushin-set, PL_GLOBAL_SEED is still cleared, with the
    # `seed_everything_per_rank` call that set it...
    monkeypatch.setenv("PL_GLOBAL_SEED", "123")
    monkeypatch.setenv("MUSHIN_SEED_PER_RANK", '{"base": 123, "seed": 123}')
    _teardown()
    assert "PL_GLOBAL_SEED" not in os.environ  # PL's, safe to reset between jobs
    assert "MUSHIN_SEED_PER_RANK" not in os.environ
    # ...and a call with nothing set at all must not raise.
    _teardown()


@pytest.mark.parametrize("name", ["MASTER_PORT", "MASTER_ADDR", "NODE_RANK"])
def test_a_variable_set_before_the_sweep_holds_for_every_cell(monkeypatch, name):
    """A rendezvous variable the user exported before the sweep (a
    MASTER_PORT a firewall opens) is the one each cell's launch uses: the
    teardown puts it back, as it found it, rather than dropping it with the
    variables mushin set. Each cell is a launch of its own, as a sweep's
    cells in one process are.

    Regression: found in an audit of the launchers: the teardown
    dropped it after the first cell, so later cells drew a random port (or
    the default address)."""
    import socket

    from lightning_fabric.plugins.environments import LightningEnvironment

    import mushin.lightning.launchers as L

    # A free port, not a fixed one: each launch holds it (`_hold_main_port`),
    # and fails on one another process holds.
    with socket.socket() as free:
        free.bind(("127.0.0.1", 0))
        port = str(free.getsockname()[1])
    preset = {"MASTER_PORT": port, "MASTER_ADDR": "10.0.0.7", "NODE_RANK": "0"}
    for var in ("LOCAL_RANK", "NODE_RANK", "WORLD_SIZE", "RANK", "MASTER_PORT"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv(name, preset[name])
    seen = []

    def child(*args, **kwargs):
        seen.append(os.environ.get(name))
        return _ExitedRank()

    monkeypatch.setattr(L, "_subprocess_call", child)
    monkeypatch.setattr(L, "sleep", lambda *_: None)
    monkeypatch.setattr(L._RankObserver, "start", lambda self: None)
    for _ in range(2):
        launcher = L._HydraReattachLauncher(
            cluster_environment=LightningEnvironment(), num_processes=2, num_nodes=1
        )
        assert launcher.launch(lambda: "ran", trainer=None) == "ran"
        L._teardown()
        assert os.environ.get(name) == preset[name]
    assert seen == [preset[name]] * 2
    # A value mushin chose over it is mushin's for the stage alone.
    _set_env(name, "1")
    _teardown()
    assert os.environ.get(name) == preset[name]


def _another_cells_store():
    """A c10d store server on a port the system picks, standing in for
    another cell's rank 0 serving its group there: started without
    multi-tenancy, so a stage's hold on the port cannot share it, as it
    cannot share another process's."""
    from torch import distributed

    import mushin.lightning.launchers as L

    # Without libuv where torch has another backend (`_rank_0_store`).
    return distributed.TCPStore(
        "127.0.0.1",
        0,
        is_master=True,
        wait_for_workers=False,
        **L._libuv_option(False),
    )


def _clear_rendezvous_variables(monkeypatch):
    for var in (
        "LOCAL_RANK",
        "NODE_RANK",
        "WORLD_SIZE",
        "RANK",
        "MASTER_ADDR",
        "MASTER_PORT",
        "STANDALONE_PORT",
    ):
        monkeypatch.delenv(var, raising=False)


def test_a_stages_ranks_reach_a_port_no_other_cell_holds(monkeypatch):
    """Lightning picks a stage's port by binding port 0 and closing it, so
    two stages that start at once on one host (a sweep's cells under
    submitit_local or joblib) can draw one port. Here the pick draws a port
    another cell's rank 0 serves its group at: the ranks this stage starts
    are given a port the stage holds, from before the first of them starts,
    and can reach no store but their own stage's.

    Regression: found in an audit of the launchers (E7): the stage's ranks
    were given the drawn port, and the stage bound it only as rank 0's
    group formed. Two cells run at once by submitit_local and given one
    port: a rank of the later one, connecting to the store it found there,
    joined the earlier one's group and trained in it, and both cells
    failed."""
    import lightning_fabric.plugins.environments.lightning as lightning_env
    from lightning_fabric.plugins.environments import LightningEnvironment

    import mushin.lightning.launchers as L

    other = _another_cells_store()
    _clear_rendezvous_variables(monkeypatch)
    monkeypatch.setattr(lightning_env, "find_free_network_port", lambda: other.port)
    seen = []

    def child(*args, **kwargs):
        port = int(os.environ["MASTER_PORT"])
        held = getattr(launcher, "_port_held", None)
        seen.append((port, held is not None and held.port == port))
        return _ExitedRank()

    monkeypatch.setattr(L, "_subprocess_call", child)
    monkeypatch.setattr(L, "sleep", lambda *_: None)
    monkeypatch.setattr(L._RankObserver, "start", lambda self: None)
    launcher = L._HydraReattachLauncher(
        cluster_environment=LightningEnvironment(), num_processes=2, num_nodes=1
    )
    assert launcher.launch(lambda: "ran", trainer=None) == "ran"
    L._teardown()
    [(port, held)] = seen
    assert port != other.port
    assert held  # the stage's own store, held while its ranks start
    assert launcher.cluster_environment.main_port == port
    assert launcher._port_held is None  # let go once its ranks are reaped


@pytest.mark.parametrize("name", ["MASTER_PORT", "STANDALONE_PORT"])
def test_a_port_the_user_set_that_another_cell_holds_fails_before_any_rank(
    monkeypatch, name
):
    """A port the user set (MASTER_PORT, or the STANDALONE_PORT Lightning's
    pick returns) that another cell's rank 0 already serves is not one the
    stage can take or move from: it fails, saying so and what to do, before
    it starts any rank.

    Regression: found in an audit of the launchers (E7): the stage started
    its ranks on that port, where they could join the other cell's group,
    and failed only once its own group could not bind it."""
    import lightning_fabric.plugins.environments.lightning as lightning_env
    from lightning_fabric.plugins.environments import LightningEnvironment

    import mushin.lightning.launchers as L

    other = _another_cells_store()
    _clear_rendezvous_variables(monkeypatch)
    monkeypatch.setenv(name, str(other.port))
    if (
        name == "STANDALONE_PORT"
        and lightning_env.find_free_network_port() != other.port
    ):
        # Lightning's pick returns STANDALONE_PORT from 2.6 on; 2.4 and 2.5
        # ignore it (the test below). On those, stand in for 2.6's pick, so
        # the case is the user's port on every release.
        monkeypatch.setattr(
            lightning_env,
            "find_free_network_port",
            lambda: int(os.environ["STANDALONE_PORT"]),
        )
    started = []
    monkeypatch.setattr(L, "_subprocess_call", lambda *a, **k: started.append(a))
    monkeypatch.setattr(L._RankObserver, "start", lambda self: None)
    launcher = L._HydraReattachLauncher(
        cluster_environment=LightningEnvironment(), num_processes=2, num_nodes=1
    )
    with pytest.raises(RuntimeError, match=rf"could not hold port {other.port}") as e:
        launcher.launch(lambda: "ran", trainer=None)
    assert f"the {name} set before the run" in str(e.value)
    assert "No rank was started" in str(e.value)
    assert started == []
    L._teardown()


def test_a_standalone_port_lightning_did_not_take_is_not_the_users(monkeypatch):
    """Lightning 2.4 and 2.5 ignore STANDALONE_PORT and pick a free port for
    a stage: that pick is Lightning's, so where it draws a port another
    cell's rank 0 serves, the stage moves to a port it holds, as it does
    with STANDALONE_PORT unset, whatever the variable says.

    Regression: the stage took the variable's presence alone for the user's
    choice and failed there, naming STANDALONE_PORT, where it could move;
    under Lightning 2.4 (the floor) the other test's STANDALONE_PORT case
    then started its ranks."""
    import lightning_fabric.plugins.environments.lightning as lightning_env
    from lightning_fabric.plugins.environments import LightningEnvironment

    import mushin.lightning.launchers as L

    other = _another_cells_store()
    _clear_rendezvous_variables(monkeypatch)
    # A port of the user's that is not the one Lightning gives the stage.
    monkeypatch.setenv("STANDALONE_PORT", str(other.port + 1))
    monkeypatch.setattr(lightning_env, "find_free_network_port", lambda: other.port)
    seen = []

    def child(*args, **kwargs):
        seen.append(int(os.environ["MASTER_PORT"]))
        return _ExitedRank()

    monkeypatch.setattr(L, "_subprocess_call", child)
    monkeypatch.setattr(L, "sleep", lambda *_: None)
    monkeypatch.setattr(L._RankObserver, "start", lambda self: None)
    launcher = L._HydraReattachLauncher(
        cluster_environment=LightningEnvironment(), num_processes=2, num_nodes=1
    )
    assert launcher.launch(lambda: "ran", trainer=None) == "ran"
    L._teardown()
    [port] = seen
    assert port != other.port
    assert launcher.cluster_environment.main_port == port


def test_a_stage_on_another_node_holds_no_port(monkeypatch):
    """Node 0 serves a stage's store; a launch on another node starts its
    ranks to reach it there and holds nothing, so a port node 0 holds (here
    on the same host, as in a two-node run tried on one machine) is no
    reason to fail."""
    from lightning_fabric.plugins.environments import LightningEnvironment

    import mushin.lightning.launchers as L

    node_0 = _another_cells_store()
    _clear_rendezvous_variables(monkeypatch)
    monkeypatch.setenv("MASTER_ADDR", "127.0.0.1")
    monkeypatch.setenv("MASTER_PORT", str(node_0.port))
    monkeypatch.setenv("NODE_RANK", "1")
    seen = []

    def child(*args, **kwargs):
        seen.append(os.environ["MASTER_PORT"])
        return _ExitedRank()

    monkeypatch.setattr(L, "_subprocess_call", child)
    monkeypatch.setattr(L, "sleep", lambda *_: None)
    monkeypatch.setattr(L._RankObserver, "start", lambda self: None)
    launcher = L._HydraReattachLauncher(
        cluster_environment=LightningEnvironment(), num_processes=2, num_nodes=2
    )
    assert launcher.launch(lambda: "ran", trainer=None) == "ran"
    L._teardown()
    assert seen == [str(node_0.port)]


def test_a_later_stage_starts_its_ranks_on_the_node_the_first_did(monkeypatch):
    """Each stage on a Trainer starts its ranks as the same node, with the
    node rank its launch found (here none, so node 0); a record of a value
    from before mushin set the variable is the one this launch found, or
    none.

    Regression: the nightly's shuffled run of 2026-12-18 hung for an hour: a
    test cleared the record of the variables a launch exported, but not that
    of what they held before (a NODE_RANK of 1). The teardown after a
    Trainer's fit, in a later test, put that 1 back, and the test stage
    started its rank as node 1 of a one-node run (rank 3 of 2), which no
    group could take: it waited out the strategy's 30-minute timeout."""
    from lightning_fabric.plugins.environments import LightningEnvironment

    import mushin.lightning.launchers as L

    _clear_rendezvous_variables(monkeypatch)
    monkeypatch.delenv("GROUP_RANK", raising=False)
    monkeypatch.setattr(L, "_MUSHIN_SET_ENV", set())
    monkeypatch.setattr(L, "_EARLIER_ENV", {"NODE_RANK": "1"})  # a stale record
    started = []

    def child(local_rank, global_rank, *args, **kwargs):
        started.append((os.environ["NODE_RANK"], global_rank))
        return _ExitedRank()

    monkeypatch.setattr(L, "_subprocess_call", child)
    monkeypatch.setattr(L, "sleep", lambda *_: None)
    monkeypatch.setattr(L._RankObserver, "start", lambda self: None)
    launcher = L._HydraReattachLauncher(
        cluster_environment=LightningEnvironment(), num_processes=2, num_nodes=1
    )
    for _ in range(2):  # a fit, then a test, as one Trainer runs them
        assert launcher.launch(lambda: "ran", trainer=None) == "ran"
        L._teardown()
        assert "NODE_RANK" not in os.environ
    assert started == [("0", 1), ("0", 1)]


@pytest.mark.parametrize(
    "variable, node_rank, nodes",
    [
        pytest.param("NODE_RANK", "1", 1, id="node-1-of-one"),
        pytest.param("GROUP_RANK", "2", 2, id="group-2-of-two"),
        pytest.param("NODE_RANK", "-1", 2, id="negative"),
    ],
)
def test_a_stage_on_no_node_of_the_trainers_starts_no_rank(
    monkeypatch, variable, node_rank, nodes
):
    """A stage whose node rank is not one of the Trainer's nodes (0 to
    ``num_nodes - 1``) is refused before it holds a port or starts a rank,
    naming the rank, the nodes and where Lightning's environment reads it.

    Regression: found with the hang above: its ranks had global ranks past
    the world size and node 0's store was not on this host, so no group
    could form, and the stage waited out the strategy's timeout (30
    minutes by default) where a value left exported from another run named
    a node the run did not have."""
    from lightning_fabric.plugins.environments import LightningEnvironment

    import mushin.lightning.launchers as L

    _clear_rendezvous_variables(monkeypatch)
    monkeypatch.delenv("GROUP_RANK", raising=False)
    monkeypatch.setenv(variable, node_rank)
    held, started = [], []
    monkeypatch.setattr(L, "_hold_main_port", held.append)
    monkeypatch.setattr(L, "_subprocess_call", lambda *a, **k: started.append(a))
    launcher = L._HydraReattachLauncher(
        cluster_environment=LightningEnvironment(), num_processes=2, num_nodes=nodes
    )
    with pytest.raises(RuntimeError) as refused:
        launcher.launch(lambda: "ran", trainer=None)
    said = str(refused.value)
    assert f"this node's rank is {node_rank}" in said
    assert f"num_nodes={nodes}, whose ranks are 0 to {nodes - 1}" in said
    assert "NODE_RANK, else GROUP_RANK" in said and "No rank was started" in said
    assert held == [] and started == []
    L._teardown()


def test_a_stage_on_no_node_names_the_environment_that_gave_its_rank():
    """Where the environment is not Lightning's own, the refusal names it
    (it gives the node rank), not Lightning's variables."""
    import mushin.lightning.launchers as L

    class OwnEnvironment:
        def node_rank(self) -> int:
            return 3

    with pytest.raises(RuntimeError, match="the one its OwnEnvironment gives") as e:
        L._check_node_rank(OwnEnvironment(), 2)
    assert "NODE_RANK" not in str(e.value)


@pytest.mark.parametrize("libuv", ["0", "1"])
def test_rank_0s_rendezvous_serves_its_group_from_the_store_held_for_it(
    monkeypatch, libuv
):
    """Contract: torch's env:// rendezvous on rank 0 serves the process
    group from the multi-tenant store server this process already runs at
    the port, rather than binding the port again, which another process
    holding it would refuse. Holding a stage's port (`_hold_main_port`)
    relies on it: a torch release that bound the port anyway would fail
    every stage with "address already in use"."""
    from datetime import timedelta

    from torch import distributed

    import mushin.lightning.launchers as L

    if libuv == "1" and sys.platform == "win32":
        pytest.skip("torch's Windows builds have no libuv")
    _clear_rendezvous_variables(monkeypatch)
    monkeypatch.setenv("USE_LIBUV", libuv)
    held = L._serve_free_store()
    monkeypatch.setenv("MASTER_ADDR", "127.0.0.1")
    monkeypatch.setenv("MASTER_PORT", str(held.port))
    distributed.init_process_group(
        "gloo", rank=0, world_size=1, timeout=timedelta(seconds=30)
    )
    try:
        distributed.barrier()
        # The group's keys are in the held server: one store, not two.
        assert held.num_keys() > 0
    finally:
        distributed.destroy_process_group()


@pytest.mark.parametrize("libuv", ["0", "1"])
def test_a_stage_holds_a_port_a_closed_store_of_its_process_served(monkeypatch, libuv):
    """A stage that moves off a held port holds one the system gives; here
    the port of a store this process served and has closed. torch's
    rendezvous still finds the stage's server there, so the group forms.

    Regression: found by CI's hydra-prerelease job on #569 (E7). The
    stage's server was started at port 0, and torch enters a multi-tenant
    server in its table of them only where no entry holds the port: the
    closed store's entry stayed, the rendezvous found it closed and bound
    the port again, and the stage failed with "address already in use".
    Here the system's pick is fixed to that port, which the bug needed the
    system to hand back by chance."""
    from datetime import timedelta

    from torch import distributed

    import mushin.lightning.launchers as L

    if libuv == "1" and sys.platform == "win32":
        pytest.skip("torch's Windows builds have no libuv")
    _clear_rendezvous_variables(monkeypatch)
    monkeypatch.setenv("USE_LIBUV", libuv)
    with pytest.raises(ValueError, match="named port"):
        L._serve_store(0)
    earlier = L._serve_store(L._free_port())
    port = earlier.port
    del earlier  # closed; torch's table keeps its entry for the port
    monkeypatch.setattr(L, "_free_port", lambda: port)
    held = L._serve_free_store()
    assert held.port == port
    monkeypatch.setenv("MASTER_ADDR", "127.0.0.1")
    monkeypatch.setenv("MASTER_PORT", str(port))
    distributed.init_process_group(
        "gloo", rank=0, world_size=1, timeout=timedelta(seconds=30)
    )
    try:
        distributed.barrier()
        assert held.num_keys() > 0  # the group's keys, in the stage's server
    finally:
        distributed.destroy_process_group()


def test_a_stage_picks_again_when_its_free_port_is_bound_first(monkeypatch):
    """Between a stage's pick of a free port and its serve there, another
    process can bind the port: the stage picks again, and gives up, before
    any rank starts, only when every pick is lost."""
    import mushin.lightning.launchers as L

    other = _another_cells_store()
    free = L._free_port()
    picks = iter([other.port, other.port, free])
    monkeypatch.setattr(L, "_free_port", lambda: next(picks))
    held = L._serve_free_store()
    assert held.port == free
    del held

    tries = []
    monkeypatch.setattr(L, "_free_port", lambda: tries.append(1) or other.port)
    with pytest.raises(RuntimeError, match="could not hold a free port") as raised:
        L._serve_free_store()
    assert len(tries) == L._FREE_PORT_TRIES
    assert "No rank was started" in str(raised.value)


def test_a_port_held_on_one_address_family_is_held(monkeypatch):
    """A port another socket holds on IPv6 alone is held: a stage's store
    is not served there over IPv4 instead, whether the port is the user's
    (the stage fails before any rank starts) or one mushin picked (the
    stage picks another).

    Regression: found as torch 2.16 reached CI's Windows legs (Dependabot's
    update of the lock), where a stage's store was served at a port
    another cell's store held, and its ranks could reach that store. torch
    bound the port, and from 2.16 binds it with libuv alone: without the
    exclusive use Windows needs, and falling back to IPv4 where the IPv6
    bind fails, as here, on every platform."""
    import socket

    from lightning_fabric.plugins.environments import LightningEnvironment
    from torch import distributed

    import mushin.lightning.launchers as L

    try:
        other = socket.socket(socket.AF_INET6, socket.SOCK_STREAM)
    except OSError:
        pytest.skip("this host has no IPv6 stack")
    with other:
        other.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 1)
        try:
            other.bind(("::", 0))
        except OSError:
            pytest.skip("this host has no IPv6 address")
        other.listen()
        port = other.getsockname()[1]
        with pytest.raises(distributed.DistNetworkError, match=f"port {port}"):
            L._serve_store(port)

        _clear_rendezvous_variables(monkeypatch)
        monkeypatch.setenv("MASTER_PORT", str(port))
        with pytest.raises(RuntimeError, match=f"could not hold port {port}"):
            L._hold_main_port(LightningEnvironment())

        monkeypatch.delenv("MASTER_PORT")
        environment = LightningEnvironment()
        environment._main_port = port  # as if Lightning had picked it
        held = L._hold_main_port(environment)
        assert held.port != port
        assert environment.main_port == held.port
        del held


def test_a_bound_store_port_is_held_by_its_socket():
    """The socket `_bind_store_port` gives listens at the port at once (a
    client connects before torch's server takes it over), and holds it: a
    second bind of the port fails, naming it. Once closed, the port is free
    again, also, off Windows, while a connection the server closed first
    waits out its close (TIME_WAIT), as it does for torch's own server.

    Regression: found as torch 2.16 reached CI's Windows legs, where
    torch's own bind of a stage's port did not hold it
    (`test_a_port_held_on_one_address_family_is_held`); mushin binds it
    since."""
    import socket
    import sys

    from torch import distributed

    import mushin.lightning.launchers as L

    held = L._bind_store_port(L._free_port())
    port = held.getsockname()[1]
    with held:
        with pytest.raises(distributed.DistNetworkError, match=f"port {port}"):
            L._bind_store_port(port)
        with socket.create_connection(("127.0.0.1", port), timeout=10):
            accepted, _ = held.accept()
            accepted.close()  # the server's end closes first: TIME_WAIT
    if sys.platform != "win32":
        L._bind_store_port(port).close()


@pytest.mark.parametrize(
    ("version", "libuv_only"),
    [
        ("2.8.0", False),
        ("2.15.1+cu128", False),
        ("2.16.0", True),
        ("2.16.0a0+git1a2b3c4", True),
        ("2.17.0.dev20270101+cpu", True),
        ("3.0.0", True),
    ],
)
def test_a_store_names_libuv_only_to_a_torch_with_another_backend(
    monkeypatch, version, libuv_only
):
    """The stage's store server and the ranks' clients pass ``use_libuv``
    to a torch that has another backend, and none to one that has only
    libuv (2.16 on), which ignores it and warns.

    Regression: found as torch 2.16 reached the lock: the clients always
    passed ``use_libuv=False``, which torch 2.16 answers with a
    FutureWarning, once in each process that ran a HydraDDP or HydraFSDP
    stage."""
    from datetime import timedelta
    from types import SimpleNamespace

    import torch

    import mushin.lightning.launchers as L

    monkeypatch.setattr(torch, "__version__", version)
    assert L._libuv_only() is libuv_only
    calls = []
    monkeypatch.setattr(L, "_bind_store_port", lambda port: _FakeSocket())
    monkeypatch.setattr(
        L.distributed, "TCPStore", lambda *args, **kwargs: calls.append(kwargs)
    )
    environment = SimpleNamespace(main_address="127.0.0.1", main_port=29500)
    L._store_client(environment, timedelta(seconds=1))
    L._serve_store(29500)
    client, server = calls
    assert ("use_libuv" in client) is not libuv_only
    assert ("use_libuv" in server) is not libuv_only
    assert server["master_listen_fd"] == _FakeSocket.FD


class _FakeSocket:
    """What `_serve_store` takes from `_bind_store_port`: a listening
    socket, whose descriptor it hands to the store's server."""

    FD = 4242

    def detach(self):
        return self.FD


def test_setup_environment_noop_when_distributed_uninitialized():
    _setup_environment()  # process group not initialized -> no-op, must not raise


@pytest.mark.parametrize(
    ("external", "launched", "num_nodes", "num_processes", "raises"),
    [
        # the launcher started 4 (e.g. ntasks_per_node=2 over 2 nodes), but the
        # Trainer expects num_nodes=2 x devices=4 = 8
        pytest.param(True, 4, 2, 4, True, id="mismatch-raises"),
        pytest.param(True, 8, 2, 4, False, id="match-ok"),  # 2 x 4 == 8
        # the single-node subprocess path: mismatched, but must be ignored
        pytest.param(False, 999, 1, 2, False, id="not-external-skips"),
    ],
)
def test_validate_external_world_size(
    external, launched, num_nodes, num_processes, raises
):
    from mushin.lightning.launchers import _validate_external_world_size

    class _Env:
        creates_processes_externally = external

        def world_size(self):
            return launched

    check = pytest.raises(RuntimeError, match="world size") if raises else nullcontext()
    with check:
        _validate_external_world_size(
            num_nodes=num_nodes, num_processes=num_processes, cluster_environment=_Env()
        )


def test_global_rank_computation():
    from mushin.lightning.launchers import _global_rank

    # node 0: local 0,1 -> global 0,1 ; node 1 with 2 GPUs/node: local 0,1 -> global 2,3
    assert _global_rank(node_rank=0, num_processes=2, local_rank=1) == 1
    assert _global_rank(node_rank=1, num_processes=2, local_rank=0) == 2
    assert _global_rank(node_rank=1, num_processes=2, local_rank=1) == 3


def test_call_children_scripts_tracks_procs_and_launch_wires_observer(monkeypatch):
    """The launcher must own its children like PL's base class: track Popen
    handles in self.procs (so kill()/signal forwarding work) and start the
    process observer over them (so every rank stops if one dies mid-stage).
    The observer gets a list of its own, which the teardown takes back."""
    import mushin.lightning.launchers as L

    fake_procs = []

    def fake_subprocess_call(
        local_rank, global_rank, testing, predicting, validating=False, **stage
    ):
        proc = _ExitedRank()
        fake_procs.append(proc)
        return proc

    observed = {}
    monkeypatch.setattr(L, "_subprocess_call", fake_subprocess_call)
    monkeypatch.setattr(L, "sleep", lambda *_: None)
    # mushin's observer, kept from running: what it was given to watch.
    monkeypatch.setattr(
        L._RankObserver,
        "start",
        lambda self: observed.update(
            obs=self._launcher._in_stage, handed=list(self._launcher._in_stage)
        ),
    )
    monkeypatch.setattr(
        L,
        "_set_num_threads_if_needed",
        lambda num_processes: observed.setdefault("threads", num_processes),
    )

    from lightning_fabric.plugins.environments import LightningEnvironment

    launcher = L._HydraReattachLauncher(
        cluster_environment=LightningEnvironment(), num_processes=3, num_nodes=1
    )
    result = launcher.launch(lambda: "ran", trainer=None)

    assert result == "ran"
    assert launcher.procs == fake_procs and len(launcher.procs) == 2
    # It watched the children through the stage; once the stage returned,
    # they were reaped and taken back from it.
    assert observed["handed"] == launcher.procs and observed["obs"] == []
    assert observed["threads"] == 3


def test_hydra_run_dir_override_is_windows_safe():
    """A re-launched rank's run dir is written with forward slashes, valid on
    every platform, and quoted as Hydra's own writer quotes (#321), so Hydra
    reads it back as written, '=' and all."""
    from pathlib import PurePosixPath, PureWindowsPath

    from hydra.core.override_parser.overrides_parser import OverridesParser

    from mushin.lightning.launchers import _hydra_run_dir_override

    def read_back(override):
        line = f"hydra.run.dir={override}"
        return OverridesParser.create().parse_overrides([line])[0].value()

    windows = _hydra_run_dir_override(PureWindowsPath(r"C:\Users\me\out"))
    assert read_back(windows) == "C:/Users/me/out"
    # '=' in the dir name still relies on the quoting
    assert read_back(_hydra_run_dir_override(PurePosixPath("/tmp/lr=0.1"))) == (
        "/tmp/lr=0.1"
    )


def _read_back(override_key, text):
    from hydra.core.override_parser.overrides_parser import OverridesParser

    line = f"{override_key}={text}"
    return OverridesParser.create().parse_overrides([line])[0].value()


@pytest.mark.parametrize(
    "path", ['/tmp/a"b', "/tmp/it's", "/tmp/a=b c", "C:/data/run 1"]
)
def test_a_relaunched_ranks_run_dir_reads_back_as_written(path):
    """A path holding a quote, '=' or a space reads back as written, through
    Hydra's parser and OmegaConf both (#321)."""
    from omegaconf import OmegaConf

    from mushin.lightning.launchers import _hydra_run_dir_override

    read = _read_back("hydra.run.dir", _hydra_run_dir_override(path))
    assert read == path
    assert OmegaConf.create({"d": read}).d == path


def test_an_escaped_interpolation_in_a_run_dir_stays_literal():
    """As the old double-quoted form, OmegaConf reads `\\${y}` as a literal
    `${y}`: no live interpolation reaches the child (workflows._quoted's `${`
    form doubles the backslash, which would make it one)."""
    from pathlib import PurePosixPath

    from omegaconf import OmegaConf

    from mushin.lightning.launchers import _hydra_run_dir_override

    # Posix: on Windows a backslash in a path is a separator.
    path = PurePosixPath("/tmp/x\\${y}")
    read = _read_back("hydra.run.dir", _hydra_run_dir_override(path))
    assert OmegaConf.create({"d": read}).d == "/tmp/x${y}"


@pytest.mark.parametrize("name", ["lr=0.1", "a,b", "it's", 'say "hi"', "plain"])
def test_a_relaunched_ranks_job_name_reads_back_as_written(name):
    """A job name from run(job_name=...) reaches each child rank as written
    (#321): bare, `=` broke the override and `,` made it a sweep."""
    from mushin.lightning.launchers import _hydra_quoted

    assert _read_back("hydra.job.name", _hydra_quoted(name)) == name


def test_interrank_delay_env_override(monkeypatch):
    from mushin.lightning.launchers import _interrank_delay

    monkeypatch.delenv("MUSHIN_DDP_LAUNCH_DELAY", raising=False)
    assert _interrank_delay() == 1.0  # deterministic default
    monkeypatch.setenv("MUSHIN_DDP_LAUNCH_DELAY", "0")
    assert _interrank_delay() == 0.0
    monkeypatch.setenv("MUSHIN_DDP_LAUNCH_DELAY", "2.5")
    assert _interrank_delay() == 2.5
    monkeypatch.setenv("MUSHIN_DDP_LAUNCH_DELAY", "-3")
    assert _interrank_delay() == 0.0  # clamped
    monkeypatch.setenv("MUSHIN_DDP_LAUNCH_DELAY", "garbage")
    assert _interrank_delay() == 1.0  # falls back to default


def test_launch_dispatches_validate_as_validating_not_fit(monkeypatch):
    """trainer.validate() dispatches as `_validate_impl`; the child ranks must
    be told to VALIDATE, not fall through to fit (which would train while rank 0
    validates -> collective mismatch/hang)."""
    from lightning_fabric.plugins.environments import LightningEnvironment

    import mushin.lightning.launchers as L

    # LightningEnvironment.creates_processes_externally is True when LOCAL_RANK
    # is set; ensure a clean env so the child-spawn branch actually runs (other
    # launcher tests leak these vars into os.environ).
    for _v in ("LOCAL_RANK", "NODE_RANK", "WORLD_SIZE", "RANK", "MASTER_PORT"):
        monkeypatch.delenv(_v, raising=False)

    captured = []

    def fake_subprocess_call(
        local_rank, global_rank, testing, predicting, validating, **stage
    ):
        captured.append(
            dict(testing=testing, predicting=predicting, validating=validating)
        )
        return _ExitedRank()

    monkeypatch.setattr(L, "_subprocess_call", fake_subprocess_call)
    monkeypatch.setattr(L, "sleep", lambda *_: None)
    monkeypatch.setattr(L._RankObserver, "start", lambda self: None)
    monkeypatch.setattr(L, "_set_num_threads_if_needed", lambda num_processes: None)

    launcher = L._HydraReattachLauncher(
        cluster_environment=LightningEnvironment(), num_processes=2, num_nodes=1
    )

    def _validate_impl():
        return "validated"

    assert launcher.launch(_validate_impl, trainer=None) == "validated"
    assert captured and all(
        c == dict(testing=False, predicting=False, validating=True) for c in captured
    )


def test_pl_main_pl_validating_calls_trainer_validate():
    from unittest.mock import MagicMock

    from mushin.lightning._pl_main import task

    trainer = MagicMock()
    module = object()
    task(trainer, module, datamodule=None, pl_validating=True)
    trainer.validate.assert_called_once()
    trainer.fit.assert_not_called()
    trainer.test.assert_not_called()


def _run_subprocess_call_in_hydra_job(monkeypatch, tmp_path, overrides, **entry):
    """hydra-zen-launch a job and invoke the REAL _subprocess_call inside it
    (local rank 1, global rank 5), with Popen captured. Returns the captured
    dict: ``command``, ``cwd`` (Popen's), ``task_cwd`` and ``output_dir``.
    ``entry`` sets the testing/predicting/validating flags (default: fit)."""
    import subprocess

    from hydra_zen import launch, make_config

    from mushin._hydra import forget_config

    # hydra-zen's launch stores under `zen_launch` without `replace=`, which
    # Hydra 1.4 warns of when a test calls this helper twice.
    forget_config("zen_launch")
    captured = {}

    class _FakeProc:
        pass

    def fake_popen(command, env=None, cwd=None):
        captured["command"] = list(command)
        captured["cwd"] = cwd
        captured["env"] = dict(env or {})
        return _FakeProc()

    def task(cfg):
        from hydra.core.hydra_config import HydraConfig

        captured["task_cwd"] = os.getcwd()
        captured["output_dir"] = HydraConfig.get().runtime.output_dir
        flags = {"testing": False, "predicting": False, **entry}
        launchers._subprocess_call(local_rank=1, global_rank=5, **flags)

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(subprocess, "Popen", fake_popen)
    # config.yaml saved by Hydra must contain `trainer` and `module` keys
    # (the launcher validates them before spawning child ranks).
    Config = make_config(trainer=1, module=2)
    jr = launch(
        Config,
        task,
        overrides=overrides,
        **version_base_kwargs(VERSION_BASE_DEFAULT),
    )
    assert jr.return_value is None  # surfaces any exception raised in the task
    return captured


@pytest.mark.parametrize("unreadable", ["not a config", "no permission"])
def test_a_saved_config_that_cannot_be_read_back_starts_no_rank(
    monkeypatch, tmp_path, unreadable
):
    """A job's saved config.yaml that `load_yaml` refuses (YamlReadError:
    what it holds is no config; OSError: it cannot be read) is refused
    before any child rank starts, naming the file, chained from the cause,
    and saying how to recover; never as the bare reader error, and never
    after a rank that would fail has started."""
    from mushin._hydra import YamlReadError

    cause = (
        YamlReadError("config.yaml: not a config (IndexError: string index)")
        if unreadable == "not a config"
        else PermissionError(13, "Permission denied")
    )

    def refused(path):
        raise cause

    monkeypatch.setattr(launchers, "load_from_yaml", refused)
    with pytest.raises(RuntimeError, match="cannot be read back") as info:
        _run_subprocess_call_in_hydra_job(monkeypatch, tmp_path, [])
    assert info.value.__cause__ is cause
    message = str(info.value)
    assert "config.yaml" in message and "no other rank was started" in message


def test_subprocess_call_locates_job_dir_without_chdir(monkeypatch, tmp_path):
    """Under version_base >= 1.2 semantics Hydra does NOT chdir into the job
    dir. The rank re-launcher must locate the job's saved config.yaml, and
    give the child the job's dir for its Hydra outputs, via HydraConfig's
    runtime output dir, not os.getcwd(); the child itself starts where rank
    0 is, so a relative path in the config names the same place on both.

    Regression: found in an audit of the launchers: the child started
    in the job's dir, so in a plain Hydra app a relative dataset root named
    another dir on every rank but rank 0."""
    captured = _run_subprocess_call_in_hydra_job(monkeypatch, tmp_path, [])

    job_dir = Path(captured["output_dir"]).resolve()
    assert Path(captured["task_cwd"]).resolve() != job_dir  # no chdir happened
    # The child starts where rank 0 is.
    assert Path(captured["cwd"]).resolve() == Path(captured["task_cwd"]).resolve()
    # the child is pointed at the job's saved config, which really exists
    cp = captured["command"][captured["command"].index("-cp") + 1]
    assert Path(cp).resolve() == (job_dir / ".hydra").resolve()
    assert (Path(cp) / "config.yaml").exists()
    # and its own hydra.run.dir is the job dir, not the launch dir
    run_dir = next(
        o for o in captured["command"] if o.startswith("hydra.run.dir=")
    ).split("=", 1)[1]
    assert Path(run_dir.strip("'\"")).resolve() == job_dir


@pytest.mark.parametrize("entry", [None, "testing", "predicting", "validating"])
def test_subprocess_call_argv(monkeypatch, tmp_path, entry):
    """The child rank's argv: this interpreter, in rank 0's UTF-8 mode (on
    or off) where the environment sets no PYTHONUTF8, with no cwd on its
    sys.path (``-P``), the prelude that sets rank 0's sys.path and runs
    ``_pl_main`` by name, the job's saved config, one flag per Trainer
    entry point (only ``entry`` true; none for fit), the local rank, then
    the job's Hydra settings. The prelude is one line with no ``"`` or
    backslash, so that Windows' quoting of a command line (subprocess's
    ``list2cmdline``, the child's argv parser) hands it over as it is."""
    monkeypatch.delenv("PYTHONUTF8", raising=False)
    captured = _run_subprocess_call_in_hydra_job(
        monkeypatch, tmp_path, [], **({entry: True} if entry else {})
    )
    options = ["-X", f"utf8={sys.flags.utf8_mode}"]
    assert captured["command"][: len(options) + 5] == [
        sys.executable,
        *options,
        "-P",
        "-c",
        launchers._CHILD_PRELUDE,
        "-cp",
    ]
    assert not set('"\\\n\r') & set(launchers._CHILD_PRELUDE)
    cmd = captured["command"][len(options) + 5 :]  # past `-cp`
    assert cmd[1:7] == [
        "-cn",
        "config.yaml",
        f"++pl_testing={'true' if entry == 'testing' else 'false'}",
        f"++pl_predicting={'true' if entry == 'predicting' else 'false'}",
        f"++pl_validating={'true' if entry == 'validating' else 'false'}",
        "++pl_local_rank=1",
    ]
    assert cmd[7].startswith("hydra.run.dir=")
    assert cmd[8] == "hydra.output_subdir=.pl_hydra_rank_5"
    assert cmd[9].startswith("hydra.job.name=")
    assert len(cmd) == 10


@pytest.mark.parametrize("given", ["1", "0", ""])
def test_a_pythonutf8_the_child_gets_decides_its_utf8_mode(
    monkeypatch, tmp_path, given
):
    """A PYTHONUTF8 in the child's environment, set and not empty as Python
    reads one, decides its UTF-8 mode, so the child gets no ``-X utf8``
    flag, which would outrank it; an empty one, which Python ignores, is
    none, and the child gets rank 0's mode."""
    monkeypatch.setenv("PYTHONUTF8", given)
    command = _run_subprocess_call_in_hydra_job(monkeypatch, tmp_path, [])["command"]
    expected = [] if given else ["-X", f"utf8={sys.flags.utf8_mode}"]
    assert command[1 : command.index("-P")] == expected


def test_subprocess_call_gives_the_child_mushins_node_limit(monkeypatch, tmp_path):
    """A child rank reads config.yaml through Hydra's loader, which on
    OmegaConf 2.4.1 refuses a file past 10,000 nodes unless told otherwise:
    it gets the limit this rank read the file with, or the user's own."""
    from mushin._hydra import NODE_LIMIT_ENV, YAML_READ_NODE_LIMIT

    monkeypatch.delenv(NODE_LIMIT_ENV, raising=False)
    got = _run_subprocess_call_in_hydra_job(monkeypatch, tmp_path, [])
    assert got["env"][NODE_LIMIT_ENV] == str(YAML_READ_NODE_LIMIT)
    monkeypatch.setenv(NODE_LIMIT_ENV, "123456")
    (tmp_path / "b").mkdir()
    got = _run_subprocess_call_in_hydra_job(monkeypatch, tmp_path / "b", [])
    assert got["env"][NODE_LIMIT_ENV] == "123456"


def test_subprocess_call_quotes_the_job_name(monkeypatch, tmp_path):
    """A job name holding `=` and `,` reaches the child rank as written: bare,
    `=` broke the override and `,` made it a sweep (#321)."""
    captured = _run_subprocess_call_in_hydra_job(
        monkeypatch, tmp_path, ["hydra.job.name='lr=0.1,a'"]
    )
    name = next(o for o in captured["command"] if o.startswith("hydra.job.name="))
    assert _read_back("hydra.job.name", name.split("=", 1)[1]) == "lr=0.1,a"


def test_subprocess_call_unchanged_when_chdir_is_on(monkeypatch, tmp_path):
    # With hydra.job.chdir=True (what mushin's run() always sets) the job dir
    # and the CWD coincide — the launcher must resolve to the same place.
    captured = _run_subprocess_call_in_hydra_job(
        monkeypatch, tmp_path, ["hydra.job.chdir=True"]
    )

    job_dir = Path(captured["output_dir"]).resolve()
    assert Path(captured["task_cwd"]).resolve() == job_dir  # chdir happened
    assert Path(captured["cwd"]).resolve() == job_dir


def test_the_lifecycle_helper_imports_on_the_installed_lightning():
    """The launcher mirrors the base launcher's thread cap through a private
    Lightning helper, imported under a guard so that a Lightning that moves
    it still imports. This fails on such a release (the latest-deps job
    runs it against the newest), rather than letting threads go uncapped
    unnoticed. (Lightning's process observer is not used: it SIGKILLs the
    driver when a rank fails; mushin's `_RankObserver` replaces it.)"""
    import mushin.lightning.launchers as L

    assert L._set_num_threads_if_needed is not None
    assert not hasattr(L, "_launch_process_observer")


def test_a_missing_lifecycle_helper_warns_once_per_process(monkeypatch):
    """When the installed Lightning has not the helper, a launch still runs,
    and says, once per process, what goes without it."""
    import warnings

    from lightning_fabric.plugins.environments import LightningEnvironment

    import mushin.lightning.launchers as L

    for name in ("LOCAL_RANK", "NODE_RANK", "WORLD_SIZE", "RANK", "MASTER_PORT"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(L, "_subprocess_call", lambda *a, **k: _ExitedRank())
    monkeypatch.setattr(L, "sleep", lambda *_: None)
    monkeypatch.setattr(L._RankObserver, "start", lambda self: None)
    monkeypatch.setattr(L, "_set_num_threads_if_needed", None)
    monkeypatch.setattr(L, "_WARNED_MISSING", set())
    monkeypatch.setattr(L, "_MUSHIN_SET_ENV", set())

    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        for _ in range(2):
            launcher = L._HydraReattachLauncher(
                cluster_environment=LightningEnvironment(), num_processes=2, num_nodes=1
            )
            assert launcher.launch(lambda: "ran", trainer=None) == "ran"
            L._teardown()
    said = sorted(
        str(w.message) for w in seen if "installed Lightning" in str(w.message)
    )
    assert len(said) == 1
    assert "`_set_num_threads_if_needed`" in said[0] and "not capped" in said[0]


@pytest.mark.parametrize("strategy", ["DDPStrategy", "FSDPStrategy"])
def test_lightnings_strategies_still_take_a_launcher_from_the_hook(
    monkeypatch, strategy
):
    """HydraDDP and HydraFSDP install their launcher by overriding
    `_configure_launcher` and setting `_launcher`, as Lightning's own
    strategies do. This fails on a Lightning that renames either (the
    latest-deps job runs it against the newest), instead of a reattach that
    sets an attribute nothing reads, and child ranks started from the
    sweep's argv."""
    import pytorch_lightning.strategies as strategies
    import torch
    from lightning_fabric.plugins.environments import LightningEnvironment

    # LightningEnvironment leaves the ranks to an external launcher, and the
    # hook sets no launcher, when LOCAL_RANK is set.
    for name in ("LOCAL_RANK", "NODE_RANK", "WORLD_SIZE", "RANK"):
        monkeypatch.delenv(name, raising=False)
    cls = getattr(strategies, strategy)
    instance = cls(
        cluster_environment=LightningEnvironment(),
        parallel_devices=[torch.device("cpu")] * 2,
    )
    assert instance._launcher is None
    cls._configure_launcher(instance)  # Lightning's own hook, not mushin's
    assert instance._launcher is not None
    assert instance.launcher is instance._launcher


@pytest.mark.parametrize("stage", ["ended", "failed"])
def test_a_rank_that_does_not_exit_is_killed_and_reaped(monkeypatch, stage):
    """A child rank still running when its stage is over is not waited on
    for ever. After a stage that ended (its function returned on rank 0,
    every rank past the stage's closing barrier), rank 0 gives it the bound
    to exit, then kills it, and the stage fails: the launch raises, naming
    its rank and pid. After one that failed on rank 0, the strategy's
    teardown kills it at once (it cannot end a stage rank 0 left), and says
    nothing of it (the failure has its own exception). Either way it has
    been reaped, and mushin's observer, which watches the children still in
    the stage, finds nothing there to take for a rank failing mid-stage.

    What the reap waited is read from the timeout it gave `Popen.wait`, not
    from the wall clock, whose granularity (about 16 ms on Windows) can
    make a wait end just short of the timeout it was given."""
    import signal
    import subprocess
    import warnings

    import torch
    from lightning_fabric.plugins.environments import LightningEnvironment
    from pytorch_lightning.accelerators import CPUAccelerator

    import mushin.lightning.launchers as L
    from mushin.lightning import HydraDDP

    for name in ("LOCAL_RANK", "NODE_RANK", "WORLD_SIZE", "RANK", "MASTER_PORT"):
        monkeypatch.delenv(name, raising=False)
    started = []

    def a_rank_that_does_not_exit(*args, **kwargs):
        started.append(
            subprocess.Popen([sys.executable, "-c", "import time; time.sleep(600)"])
        )
        return started[-1]

    waits = []
    real_wait = subprocess.Popen.wait

    def wait(self, timeout=None):
        if self in started:
            waits.append(timeout)
        return real_wait(self, timeout=timeout)

    monkeypatch.setattr(subprocess.Popen, "wait", wait)
    observers = []
    # mushin's observer, kept from running: looked through by hand below.
    monkeypatch.setattr(L._RankObserver, "start", lambda self: observers.append(self))
    monkeypatch.setattr(L, "_subprocess_call", a_rank_that_does_not_exit)
    monkeypatch.setattr(L, "sleep", lambda *_: None)
    bound = 1.0 if stage == "ended" else L._RANK_EXIT_TIMEOUT
    monkeypatch.setattr(L, "_RANK_EXIT_TIMEOUT", bound)
    strategy = HydraDDP(
        accelerator=CPUAccelerator(),
        cluster_environment=LightningEnvironment(),
        parallel_devices=[torch.device("cpu")] * 2,
    )
    strategy._configure_launcher()

    def the_stage():
        if stage == "failed":
            raise ValueError("the stage failed on rank 0")
        return "ran"

    try:
        with warnings.catch_warnings(record=True) as seen:
            warnings.simplefilter("always")
            if stage == "failed":
                with pytest.raises(ValueError, match="failed on rank 0"):
                    strategy.launcher.launch(the_stage, trainer=None)
                strategy.teardown()  # as Lightning tears down a failed stage
            else:
                with pytest.raises(RuntimeError, match="not cleanly") as failed:
                    strategy.launcher.launch(the_stage, trainer=None)
        (child,) = started
        (observer,) = observers
        assert child.returncode is not None  # reaped: rank 0 waited on it
        # The killed rank is no failure it acts on: none is left to watch.
        assert observer.look() is False and strategy.launcher._failure is None
    finally:
        for proc in started:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
    if sys.platform != "win32":
        assert child.returncode == -signal.SIGKILL
    # The first wait is the bound, or none; the second, the killed rank's.
    first, after_kill = waits[:2]
    assert after_kill == L._KILLED_RANK_TIMEOUT
    said = [str(w.message) for w in seen if "HydraDDP" in str(w.message)]
    assert said == []
    if stage == "ended":
        assert bound - 0.5 < first <= bound
        message = str(failed.value)
        assert f"rank 1 (pid {child.pid}) was killed" in message
        assert f"{bound:g} s after the stage" in message
    else:
        assert first == 0  # not the bound: at once


@pytest.mark.parametrize(
    "ckpt_path",
    [
        None,
        "/runs/checkpoints/epoch=0-step=2.ckpt",
        Path("/runs/it's here/${not.an.interpolation}=last.ckpt"),
    ],
)
@pytest.mark.parametrize("weights_only", [None, True, False])
def test_a_child_rank_gets_the_stage_checkpoint_as_written(
    monkeypatch, tmp_path, ckpt_path, weights_only
):
    """The checkpoint a child rank's stage restores reaches it in its
    environment exactly as rank 0 restores it (no override, which OmegaConf
    would read a `${` in as an interpolation), with the stage's
    `weights_only`; neither is set where the stage has none, whatever this
    process inherited."""
    from mushin.lightning.launchers import CKPT_PATH_ENV, WEIGHTS_ONLY_ENV

    monkeypatch.setenv(CKPT_PATH_ENV, "/inherited.ckpt")
    monkeypatch.setenv(WEIGHTS_ONLY_ENV, "true")
    env = _run_subprocess_call_in_hydra_job(
        monkeypatch, tmp_path, [], ckpt_path=ckpt_path, weights_only=weights_only
    )["env"]
    assert env.get(CKPT_PATH_ENV) == (None if ckpt_path is None else str(ckpt_path))
    assert env.get(WEIGHTS_ONLY_ENV) == (
        None if weights_only is None else str(weights_only).lower()
    )


@pytest.mark.parametrize("then", [None, "seed_everything", "teardown", "inherited"])
def test_a_child_rank_gets_the_seed_everything_per_rank_call_that_holds(
    monkeypatch, tmp_path, then
):
    """A `seed_everything_per_rank` call this rank made (in the task, which
    a child rank does not run) reaches the child, for it to make with its
    own rank (`_pl_main.main`), while the seed it set is Lightning's; not
    after a `seed_everything` of the user's, whose one seed every rank
    takes as Lightning hands it on, nor after a stage's teardown, nor where
    this process only inherited the call.

    Regression: found in an audit of the launchers: the child got none, and
    took this rank's seed from the ``PL_GLOBAL_SEED`` it inherits."""
    import json

    from pytorch_lightning import seed_everything

    from mushin.lightning import seed_everything_per_rank
    from mushin.lightning._cluster import SEED_PER_RANK_ENV

    for name in ("MUSHIN_PL_CHILD_RANK", "RANK", "SLURM_PROCID", "LOCAL_RANK"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.delenv("SUBMITIT_LOCAL_GLOBALID", raising=False)
    # Lightning's seed_everything exports these, and mushin the call; set
    # through monkeypatch first, they are put back after the test.
    for name in ("PL_GLOBAL_SEED", "PL_SEED_WORKERS", SEED_PER_RANK_ENV):
        monkeypatch.setenv(name, "")
        monkeypatch.delenv(name)
    monkeypatch.chdir(tmp_path)  # where the call records its seed
    if then == "inherited":
        call = {"base": 1234, "seed": 1235, "workers": True}
        monkeypatch.setenv(SEED_PER_RANK_ENV, json.dumps(call))
    else:
        assert seed_everything_per_rank(1234, workers=False) == 1234
    if then == "seed_everything":
        seed_everything(99)
    elif then == "teardown":
        launchers._teardown()
    env = _run_subprocess_call_in_hydra_job(monkeypatch, tmp_path, [])["env"]
    if then is None:
        call = json.loads(env[SEED_PER_RANK_ENV])
        assert call == {"base": 1234, "seed": 1234, "workers": False}
    else:
        assert SEED_PER_RANK_ENV not in env


@pytest.mark.parametrize("strategy", ["HydraDDP", "HydraFSDP"])
@pytest.mark.parametrize("rank", [0, 3])
@pytest.mark.parametrize("then", [None, "seed_everything", "none"])
def test_the_distributed_sampler_takes_the_base_of_a_per_rank_seed(
    monkeypatch, tmp_path, strategy, rank, then
):
    """Lightning seeds the DistributedSampler it injects with
    ``PL_GLOBAL_SEED``, which `seed_everything_per_rank` sets to ``base +
    rank``; HydraDDP and HydraFSDP give the sampler the call's ``base``
    instead, the same on every rank, while the call's seed holds. After a
    `seed_everything` of the user's, or with no call, they leave the seed
    to Lightning, which then holds one seed on every rank.

    Regression: found by review of the launchers audit's fixes: each rank
    shuffled the dataset by its own seed and took its share of that
    permutation, so an epoch gave some examples to two ranks and others to
    none."""
    from pytorch_lightning import seed_everything

    from mushin.lightning import HydraDDP, HydraFSDP, seed_everything_per_rank
    from mushin.lightning._cluster import SEED_PER_RANK_ENV

    for name in ("RANK", "SLURM_PROCID", "LOCAL_RANK", "SUBMITIT_LOCAL_GLOBALID"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("MUSHIN_PL_CHILD_RANK", str(rank))
    # Lightning's seed_everything exports these, and mushin the call; set
    # through monkeypatch first, they are put back after the test.
    for name in ("PL_GLOBAL_SEED", "PL_SEED_WORKERS", SEED_PER_RANK_ENV):
        monkeypatch.setenv(name, "")
        monkeypatch.delenv(name)
    monkeypatch.chdir(tmp_path)  # where the call records its seed
    if then != "none":
        assert seed_everything_per_rank(1234) == 1234 + rank
    if then == "seed_everything":
        seed_everything(99)
    kwargs = {"HydraDDP": HydraDDP, "HydraFSDP": HydraFSDP}[
        strategy
    ]().distributed_sampler_kwargs
    if then is None:
        assert kwargs["seed"] == 1234
    else:
        assert "seed" not in kwargs


@pytest.mark.parametrize("entry", ["fit", "validate", "test", "predict"])
@pytest.mark.parametrize(
    "environment",
    [
        {},
        {"MUSHIN_PL_CKPT_PATH": "/runs/epoch=0-step=2.ckpt"},
        {"MUSHIN_PL_CKPT_PATH": "/runs/last.ckpt", "MUSHIN_PL_WEIGHTS_ONLY": "false"},
        {"MUSHIN_PL_WEIGHTS_ONLY": "true"},
    ],
)
def test_a_child_rank_runs_its_stage_from_the_checkpoint_rank_0_restores(
    monkeypatch, entry, environment
):
    """`_pl_main` runs the child's stage with the checkpoint, and the
    `weights_only`, its environment names (none where it names none)."""
    from unittest.mock import MagicMock

    from mushin.lightning._pl_main import task
    from mushin.lightning.launchers import CKPT_PATH_ENV, WEIGHTS_ONLY_ENV

    for name in (CKPT_PATH_ENV, WEIGHTS_ONLY_ENV):
        monkeypatch.delenv(name, raising=False)
    for name, value in environment.items():
        monkeypatch.setenv(name, value)
    trainer, module = MagicMock(), object()
    flag = {
        "validate": "pl_validating",
        "test": "pl_testing",
        "predict": "pl_predicting",
    }
    task(
        trainer,
        module,
        datamodule=None,
        **({flag[entry]: True} if entry in flag else {}),
    )
    expected = dict(datamodule=None, ckpt_path=environment.get(CKPT_PATH_ENV))
    if WEIGHTS_ONLY_ENV in environment:
        expected["weights_only"] = environment[WEIGHTS_ONLY_ENV] == "true"
    getattr(trainer, entry).assert_called_once_with(module, **expected)


def test_a_lightning_without_the_checkpoint_resolution_warns_once(monkeypatch):
    """Where the installed Lightning has moved its resolution of a stage's
    `ckpt_path`, a "best" or "last" is not handed on unresolved (a child
    rank would resolve it from no state of its own): the children restore
    none, and the launch says so, once per process. A path still goes as
    given."""
    import warnings

    import mushin.lightning.launchers as L

    monkeypatch.setattr(L, "_WARNED_MISSING", set())

    def _test_impl(model=None, dataloaders=None, ckpt_path=None, weights_only=None):
        pass

    no_resolution = object()  # a Trainer with no `_checkpoint_connector`
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        for _ in range(2):
            got = L._stage_checkpoint(
                no_resolution, _test_impl, (None, None, "best", False), {}
            )
            assert got == (None, False)
        path = "/runs/epoch=0-step=2.ckpt"
        assert L._stage_checkpoint(
            no_resolution, _test_impl, (), dict(ckpt_path=path)
        ) == (
            path,
            None,
        )
    said = [str(w.message) for w in seen if "installed Lightning" in str(w.message)]
    assert len(said) == 1 and "_select_ckpt_path" in said[0]


def _strategy_set_up_on(path, monkeypatch, calls, setups=1):
    """A HydraDDP strategy as the Trainer builds it on ``path`` (rank 0 of
    the single-node path, which starts the other ranks; a ``child`` rank
    it started; or an ``external`` rank, which torchrun or SLURM started),
    with a process group alive in this process, set up for ``setups``
    stages: up to the group, which Lightning forms next and which this
    leaves out. It records in ``calls`` each destroy of the group and each
    `atexit` hook registered."""
    import torch
    from lightning_fabric.plugins.environments import LightningEnvironment
    from pytorch_lightning.accelerators import CPUAccelerator
    from pytorch_lightning.strategies import DDPStrategy

    from mushin.lightning import HydraDDP

    monkeypatch.setattr(DDPStrategy, "setup_environment", lambda self: None)
    monkeypatch.setattr(launchers.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(
        launchers.distributed,
        "destroy_process_group",
        lambda group=None: calls.append("destroyed"),
    )
    monkeypatch.setattr(launchers.atexit, "register", calls.append)
    monkeypatch.setattr(launchers, "_AT_EXIT_PID", None)
    monkeypatch.setattr(launchers, "_rank_0_watch", lambda: lambda: True)
    for name in ("LOCAL_RANK", "NODE_RANK", "WORLD_SIZE", "RANK"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.delenv(launchers.CHILD_RANK_ENV, raising=False)
    if path != "rank 0":
        # LightningEnvironment leaves the ranks to the launcher when
        # LOCAL_RANK is set: torchrun sets it, and so does rank 0 for the
        # ranks it starts.
        monkeypatch.setenv("LOCAL_RANK", "1")
        monkeypatch.setenv("WORLD_SIZE", "2")
    if path == "child":
        monkeypatch.setenv(launchers.CHILD_RANK_ENV, "1")
    strategy = HydraDDP(
        accelerator=CPUAccelerator(),
        cluster_environment=LightningEnvironment(),
        parallel_devices=[torch.device("cpu")] * 2,
    )
    strategy.set_world_ranks()  # as the Trainer does, before the launcher
    strategy._configure_launcher()
    for _ in range(setups):
        strategy.setup_environment()
    return strategy


@pytest.mark.parametrize("path", ["rank 0", "child"])
def test_a_rank_on_the_single_node_path_destroys_a_stale_group_at_setup(
    monkeypatch, path
):
    """On the single-node path a group alive as a stage starts is stale
    (rank 0's last stage's, whose ranks have exited), and is destroyed, and
    no exit-time destroy is registered: rank 0 destroys its group as its
    stage ends, and a child as its stage returns (`_destroy_rank_group`)."""
    calls = []
    _strategy_set_up_on(path, monkeypatch, calls)
    assert calls == ["destroyed"]


def test_an_external_rank_keeps_its_group_and_registers_its_destroy_once(
    monkeypatch,
):
    """A rank an external launcher started keeps a group an earlier stage
    formed, at every stage, and registers the group's destroy at exit once.

    Regression: unreleased (#528): each stage's setup destroyed the group
    and Lightning formed another, whose rendezvous could read the old
    group's addresses from torchrun's store; and nothing destroyed the last
    group before the process exited."""
    calls = []
    _strategy_set_up_on("external", monkeypatch, calls, setups=3)
    assert calls == [launchers._destroy_group_at_exit]
    assert launchers._AT_EXIT_PID == os.getpid()


def test_an_external_ranks_failed_stage_still_destroys_its_group_at_exit(
    monkeypatch,
):
    """A stage that raises on an external rank leaves the exit-time destroy
    in place: the rank's exit code is what its launcher reports, and one
    that exits with its group alive can abort.

    Regression: unreleased (#530's min-versions run): the hook skipped the
    destroy after a failed stage, and a torchrun rank whose task caught the
    stage's error aborted at exit ("terminate called without an active
    exception", -6)."""
    calls = []
    strategy = _strategy_set_up_on("external", monkeypatch, calls)
    strategy.on_exception(RuntimeError("the stage failed"))
    assert calls == [launchers._destroy_group_at_exit]
    launchers._destroy_group_at_exit()
    assert calls == [launchers._destroy_group_at_exit, "destroyed"]


@pytest.mark.parametrize(
    ("pid", "initialized", "destroyed"),
    [
        pytest.param("ours", True, True, id="destroys"),
        pytest.param("parent", True, False, id="in-a-fork"),
        pytest.param("ours", False, False, id="no-group"),
    ],
)
def test_the_exit_destroy_runs_only_in_its_process_with_a_group_to_destroy(
    monkeypatch, pid, initialized, destroyed
):
    """`_destroy_group_at_exit` destroys the group in the process that
    registered it, if a group is there; a fork, which inherits the hook,
    leaves its parent's group alone."""
    calls = []
    monkeypatch.setattr(
        launchers, "_AT_EXIT_PID", os.getpid() if pid == "ours" else os.getpid() + 1
    )
    monkeypatch.setattr(launchers.distributed, "is_initialized", lambda: initialized)
    monkeypatch.setattr(
        launchers.distributed,
        "destroy_process_group",
        lambda group=None: calls.append("destroyed"),
    )
    launchers._destroy_group_at_exit()
    assert calls == (["destroyed"] if destroyed else [])
