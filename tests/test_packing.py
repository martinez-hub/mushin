# Copyright 2023, MASSACHUSETTS INSTITUTE OF TECHNOLOGY
# SPDX-License-Identifier: MIT
import json
import os

import pytest


def _unset_visible_devices(monkeypatch):
    """Unset CUDA_VISIBLE_DEVICES for the test, and again after it.
    ``monkeypatch.delenv`` of a variable that is not set records nothing to
    undo, so the value ``pin_gpu_round_robin`` then sets outlived the test
    (and pinned the GPU of every later test in the process); set first, the
    variable is put back as it was, unset included."""
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES")


def test_round_robin_mapping(monkeypatch):
    from mushin._packing import pin_gpu_round_robin

    for job_index, expected in [(0, "0"), (1, "1"), (4, "0"), (5, "1")]:
        _unset_visible_devices(monkeypatch)
        gpu = pin_gpu_round_robin(num_gpus=4, job_index=job_index)
        assert gpu == int(expected)
        assert os.environ["CUDA_VISIBLE_DEVICES"] == expected


def test_num_gpus_must_be_positive():
    from mushin._packing import pin_gpu_round_robin

    with pytest.raises(ValueError, match="num_gpus"):
        pin_gpu_round_robin(num_gpus=0)
    with pytest.raises(ValueError, match="num_gpus"):
        pin_gpu_round_robin(num_gpus=-1)


def test_a_single_gpu_takes_every_job(monkeypatch):
    """num_gpus=1, the least allowed, is accepted: every job lands on GPU 0."""
    from mushin._packing import pin_gpu_round_robin

    for job_index in (0, 1, 7):
        _unset_visible_devices(monkeypatch)
        assert pin_gpu_round_robin(num_gpus=1, job_index=job_index) == 0
        assert os.environ["CUDA_VISIBLE_DEVICES"] == "0"


def _fake_hydra(monkeypatch, cfg=None):
    """Stand in for HydraConfig: initialized, returning `cfg`, iff one is given.

    Uninitialized, the fake has no `get` at all, so a helper that reads the
    config without checking `initialized()` first fails loudly.
    """
    import hydra.core.hydra_config as hc

    class _FakeHydraConfig:
        @staticmethod
        def initialized():
            return cfg is not None

    if cfg is not None:
        _FakeHydraConfig.get = staticmethod(lambda: cfg)
    # the helper does `from hydra.core.hydra_config import HydraConfig` at call
    # time, so patching the attribute on the module is seen by the function.
    monkeypatch.setattr(hc, "HydraConfig", _FakeHydraConfig)


def test_job_index_defaults_to_hydra_job_num(monkeypatch):
    from omegaconf import OmegaConf

    from mushin._packing import pin_gpu_round_robin

    # HydraConfig.get() returns the HydraConf node itself, so the job is at the
    # top level (`.job.num`), not under a `.hydra` wrapper.
    _fake_hydra(monkeypatch, OmegaConf.create({"job": {"num": 3}}))
    _unset_visible_devices(monkeypatch)

    gpu = pin_gpu_round_robin(num_gpus=2)  # 3 % 2 == 1
    assert gpu == 1
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "1"


@pytest.mark.parametrize(
    "hydra_cfg",
    [
        pytest.param(None, id="no-active-hydra"),
        # single-run (plain @hydra.main): HydraConfig is initialized but job.num
        # is MISSING. Must raise the friendly RuntimeError, not an OmegaConf error.
        pytest.param({"job": {"num": "???"}}, id="missing-job-num"),  # ??? == MISSING
    ],
)
def test_no_job_index_raises(monkeypatch, hydra_cfg):
    from omegaconf import OmegaConf

    from mushin._packing import pin_gpu_round_robin

    _fake_hydra(monkeypatch, None if hydra_cfg is None else OmegaConf.create(hydra_cfg))
    with pytest.raises(RuntimeError, match="job_index") as info:
        pin_gpu_round_robin(num_gpus=2)
    # The names a user acts on, as written: the config key the index comes
    # from, the flag that sets it, and the argument that replaces it.
    message = str(info.value)
    for name in ("hydra.job.num", "--multirun", "job_index="):
        assert name in message


def test_raises_when_cuda_already_initialized(monkeypatch):
    # A reused worker whose first job already touched CUDA cannot be re-pinned;
    # fail loud instead of silently leaving the job on the previous GPU.
    import torch

    from mushin._packing import pin_gpu_round_robin

    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
    _unset_visible_devices(monkeypatch)

    with pytest.raises(RuntimeError, match="already initialized") as info:
        pin_gpu_round_robin(num_gpus=2, job_index=1)
    assert "CUDA_VISIBLE_DEVICES" in str(info.value)  # the variable, as spelled
    # nothing was changed before the raise
    assert "CUDA_VISIBLE_DEVICES" not in os.environ


def test_a_sweep_task_pins_its_gpu_first_on_a_gpu_node(tmp_path, monkeypatch):
    """The packing guide's pattern, a task that calls pin_gpu_round_robin
    before any CUDA use, runs on a GPU node: nothing mushin does before the
    task (its provenance record included) initializes CUDA.

    Regression: the record written before each task read cuDNN's version,
    which a recent torch takes only after asking every device for its
    compute capability, initializing CUDA; pin_gpu_round_robin then raised
    in every job, and no cell ran."""
    import torch

    from mushin import _provenance, multirun
    from mushin._packing import pin_gpu_round_robin
    from mushin.workflows import MultiRunMetricsWorkflow

    # A GPU node, as torch sees one: the first query that reaches a device
    # initializes CUDA, and cuDNN asks every device before its version.
    cuda = {"initialized": False}

    def reach_device(answer):
        def query(*args):
            cuda["initialized"] = True
            return answer

        return query

    def cudnn_version():
        if torch.cuda.is_available():
            torch.cuda.get_device_capability(0)
        return 91000

    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: cuda["initialized"])
    monkeypatch.setattr(torch.cuda, "is_available", reach_device(True))
    monkeypatch.setattr(torch.cuda, "get_device_capability", reach_device((9, 0)))
    monkeypatch.setattr(torch.cuda, "get_device_name", reach_device("NVIDIA H100"))
    monkeypatch.setattr(torch.backends.cudnn, "is_available", lambda: True)
    monkeypatch.setattr(torch.backends.cudnn, "version", cudnn_version)
    monkeypatch.setattr(
        torch.backends.mps, "is_available", lambda: False, raising=False
    )
    monkeypatch.setattr(_provenance, "_ACCELERATOR_SEEN", {})
    _unset_visible_devices(monkeypatch)
    pinned = []

    class Packed(MultiRunMetricsWorkflow):
        @staticmethod
        def task(x=0):
            pinned.append(pin_gpu_round_robin(num_gpus=2))
            # Each job in a fresh process, as the guide requires: this test's
            # jobs share one, so the pin is undone once it is read.
            del os.environ["CUDA_VISIBLE_DEVICES"]
            return dict(v=float(x))

    wf = Packed()
    wf.run(x=multirun([0, 1]), working_dir=str(tmp_path), on_error="raise")
    assert pinned == [0, 1]
    assert wf.to_xarray()["v"].values.tolist() == [0.0, 1.0]
    assert not cuda["initialized"]
    # Each cell's record says what its process saw: no device, and no cuDNN
    # version, which waits for the task to initialize CUDA.
    records = sorted(tmp_path.rglob("mushin_provenance.json"))
    assert len(records) == 2
    for record in records:
        assert json.loads(record.read_text())["accelerator"] == {
            "cuda": torch.version.cuda,
            "cudnn": None,
            "device": None,
        }


def test_indexes_into_existing_allocation(monkeypatch):
    # SLURM/containers may restrict the process to a device subset; the helper
    # must select from that pool, not overwrite it with a bare ordinal.
    from mushin._packing import pin_gpu_round_robin

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "4,5")

    slot = pin_gpu_round_robin(num_gpus=2, job_index=3)  # 3 % 2 == 1 -> "5"
    assert slot == 1
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "5"

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "4,5")  # restore the allocation
    slot = pin_gpu_round_robin(num_gpus=2, job_index=2)  # 2 % 2 == 0 -> "4"
    assert slot == 0
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "4"


def test_num_gpus_exceeding_allocation_raises(monkeypatch):
    from mushin._packing import pin_gpu_round_robin

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "4,5")
    with pytest.raises(ValueError, match="exceeds"):
        pin_gpu_round_robin(num_gpus=4, job_index=0)


def test_explicit_empty_allocation_is_preserved(monkeypatch):
    # CUDA_VISIBLE_DEVICES="" deliberately hides all GPUs; refuse to un-hide one.
    from mushin._packing import pin_gpu_round_robin

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    with pytest.raises(RuntimeError, match="empty allocation") as info:
        pin_gpu_round_robin(num_gpus=2, job_index=0)
    assert "CUDA_VISIBLE_DEVICES" in str(info.value)  # the variable to unset
    assert os.environ["CUDA_VISIBLE_DEVICES"] == ""  # untouched


def test_pin_gpu_round_robin_exported():
    import mushin
    from mushin import pin_gpu_round_robin

    assert "pin_gpu_round_robin" in mushin.__all__
    assert callable(pin_gpu_round_robin)
