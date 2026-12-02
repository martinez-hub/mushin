# Copyright 2023, MASSACHUSETTS INSTITUTE OF TECHNOLOGY
# SPDX-License-Identifier: MIT

import pytest


def test_hydra_fsdp_is_fsdp_strategy_with_mixin():
    from pytorch_lightning.strategies import FSDPStrategy

    from mushin.lightning.launchers import HydraFSDP, _HydraReattachMixin

    assert issubclass(HydraFSDP, FSDPStrategy)
    assert issubclass(HydraFSDP, _HydraReattachMixin)


def test_hydra_fsdp_configures_reattach_launcher_single_node():
    import torch

    from mushin.lightning.launchers import HydraFSDP, _HydraReattachLauncher

    strat = HydraFSDP.__new__(HydraFSDP)  # avoid full __init__/accelerator setup

    class _Env:
        creates_processes_externally = False

        def local_rank(self):
            return 0

    strat.cluster_environment = _Env()
    strat.kwargs = {}
    # num_processes is derived from parallel_devices on FSDPStrategy; FSDP
    # runs on GPUs (a device object needs none)
    strat.parallel_devices = [torch.device("cuda", i) for i in range(2)]
    strat.num_nodes = 1
    strat._timeout = None  # as FSDPStrategy.__init__ sets it, by default
    strat._configure_launcher()
    assert isinstance(strat._launcher, _HydraReattachLauncher)
    # The launcher must receive the correct topology: a swapped num_processes/
    # num_nodes wiring bug would still pass an isinstance check but break the
    # WORLD_SIZE computation and the rank-spawn loop bound.
    assert strat._launcher.num_processes == 2
    assert strat._launcher.num_nodes == 1


def test_hydra_fsdp_steps_aside_under_external_launcher():
    import torch

    from mushin.lightning.launchers import HydraFSDP

    strat = HydraFSDP.__new__(HydraFSDP)

    class _Env:
        creates_processes_externally = True

        def local_rank(self):
            return 0

    strat.cluster_environment = _Env()
    strat.kwargs = {}
    # num_processes is derived from parallel_devices on FSDPStrategy; FSDP
    # runs on GPUs (a device object needs none)
    strat.parallel_devices = [torch.device("cuda", i) for i in range(4)]
    strat.num_nodes = 2
    strat._launcher = None
    strat._configure_launcher()
    assert strat._launcher is None


def test_hydra_fsdp_exported():
    import mushin
    from mushin import HydraFSDP as A
    from mushin.lightning import HydraFSDP as B

    assert A is B
    assert "HydraFSDP" in mushin.__all__
    assert "HydraFSDP" in mushin.lightning.__all__


def _hydra_fsdp(monkeypatch, path, devices, nodes=1, **kwargs):
    """A HydraFSDP strategy as the Trainer builds it, its launcher configured,
    and set up as its stage starts, up to the process group (which Lightning
    forms next, and which this leaves out), on ``path``: "mushin" (it starts
    the other ranks: no LOCAL_RANK set) or "external" (an external launcher
    started this rank: LOCAL_RANK set, as torchrun sets it). ``devices`` are
    this node's."""
    from lightning_fabric.plugins.environments import LightningEnvironment
    from pytorch_lightning.strategies import FSDPStrategy

    from mushin.lightning import HydraFSDP

    monkeypatch.setattr(FSDPStrategy, "setup_environment", lambda self: None)

    for name in ("LOCAL_RANK", "NODE_RANK", "WORLD_SIZE", "RANK"):
        monkeypatch.delenv(name, raising=False)
    if path == "external":
        monkeypatch.setenv("LOCAL_RANK", "0")
    strategy = HydraFSDP(
        cluster_environment=LightningEnvironment(), parallel_devices=devices, **kwargs
    )
    strategy.num_nodes = nodes
    strategy.set_world_ranks()  # as the Trainer does, before the launcher
    strategy._configure_launcher()
    strategy.setup_environment()
    return strategy


@pytest.mark.parametrize("path", ["mushin", "external"])
@pytest.mark.parametrize(
    "user", [{}, {"sync_module_states": True}, {"sync_module_states": False}]
)
def test_rank_0s_module_states_reach_every_rank_unless_the_user_says(
    monkeypatch, path, user
):
    """On GPUs, HydraFSDP has FSDP broadcast rank 0's module states to every
    rank as it wraps the module, on either launch path: the other ranks
    build their own module (from the config, or with a seed of their own),
    and whatever rank 0's task did to its module (a checkpoint load, a
    custom init) would otherwise be missing from the model FSDP shards. A
    `sync_module_states` the user gave, either way, is kept."""
    import torch

    from mushin.lightning.launchers import _HydraReattachLauncher

    devices = [torch.device("cuda", i) for i in range(2)]
    strategy = _hydra_fsdp(monkeypatch, path, devices, **user)
    assert strategy.kwargs["sync_module_states"] is user.get("sync_module_states", True)
    # Lightning hands FSDP these kwargs as they are (`_setup_model`).
    assert strategy.kwargs["use_orig_params"] is True
    started_here = isinstance(strategy.launcher, _HydraReattachLauncher)
    assert started_here is (path == "mushin")


@pytest.mark.parametrize("path", ["mushin", "external"])
@pytest.mark.parametrize("device", ["cpu", "mps"])
@pytest.mark.parametrize(
    "devices, nodes",
    [(1, 1), (2, 1), (1, 2)],
    ids=["one-rank", "two-devices", "two-nodes"],
)
def test_a_run_of_several_ranks_off_cuda_is_refused(
    monkeypatch, path, device, devices, nodes
):
    """Off CUDA, where torch will not broadcast a module's states for FSDP
    (it refuses `sync_module_states` for CPU tensors), a HydraFSDP run of more
    than one rank, over devices or nodes, is refused as its stage starts,
    saying why and pointing to HydraDDP, rather than shard modules that
    disagree. A run of one rank has nothing to share: it goes on, without
    the flag torch would refuse."""
    import torch

    on = [torch.device(device, 0)] * devices
    if devices * nodes > 1:
        with pytest.raises(RuntimeError) as refused:
            _hydra_fsdp(monkeypatch, path, on, nodes)
        said = str(refused.value)
        assert "sync_module_states" in said and "HydraDDP" in said
        assert f"{devices * nodes} ranks are on {device!r} devices" in said
    else:
        strategy = _hydra_fsdp(monkeypatch, path, on, nodes)
        assert "sync_module_states" not in strategy.kwargs


def test_a_devices_tasks_mismatch_under_torchrun_says_so(monkeypatch):
    """Rank 1 of a torchrun launch of 2 processes per node whose Trainer says
    `devices=1` gets mushin's world-size-mismatch error as its stage starts,
    as HydraDDP's does: the Trainer builds, and HydraFSDP reads this rank's
    device only once the world size holds.

    Regression: unreleased (found in review): HydraFSDP read it while the
    Trainer was built, and a rank past the Trainer's devices raised a bare
    IndexError."""
    from pytorch_lightning import Trainer
    from pytorch_lightning.strategies import FSDPStrategy

    from mushin.lightning import HydraFSDP

    monkeypatch.setattr(FSDPStrategy, "setup_environment", lambda self: None)
    for name, value in dict(
        RANK="1",
        LOCAL_RANK="1",
        WORLD_SIZE="2",
        LOCAL_WORLD_SIZE="2",
        GROUP_RANK="0",
        MASTER_ADDR="127.0.0.1",
        MASTER_PORT="29599",
        TORCHELASTIC_RUN_ID="x",
    ).items():
        monkeypatch.setenv(name, value)
    trainer = Trainer(
        accelerator="cpu",
        devices=1,
        strategy=HydraFSDP(),
        logger=False,
        enable_progress_bar=False,
    )
    with pytest.raises(RuntimeError, match="world size mismatch"):
        trainer.strategy.setup_environment()
