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


@pytest.fixture(autouse=True)
def _fresh_process_state(monkeypatch):
    """Each test starts as a process no earlier pin ran in."""
    import mushin._packing as packing

    monkeypatch.setattr(packing, "_ALLOCATION", None)
    monkeypatch.setattr(packing, "_PINNED", None)
    monkeypatch.setattr(packing, "_CELLS_STARTED", 0)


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

    import mushin._packing as packing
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
            # jobs share one, so the pin is undone once it is read, and the
            # process forgets the cell, as the next job's fresh one would
            # (`pin_gpu_round_robin` refuses a second cell of one process
            # with torch imported). `_fresh_process_state` restores both.
            del os.environ["CUDA_VISIBLE_DEVICES"]
            packing._PINNED = packing._ALLOCATION = None
            packing._CELLS_STARTED = 0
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


# --------------------------------------------------------------------------
# A worker process a launcher reuses for another job.


def test_a_reused_worker_goes_on_for_the_same_gpu(monkeypatch):
    """Its earlier job's pin is the GPU this job maps to: nothing to move.
    Before, the earlier pin was read as a one-device allocation, and every
    later job raised ``num_gpus=2 exceeds the 1 device(s)``."""
    from mushin._packing import pin_gpu_round_robin

    _unset_visible_devices(monkeypatch)
    assert pin_gpu_round_robin(num_gpus=2, job_index=0) == 0
    assert pin_gpu_round_robin(num_gpus=2, job_index=2) == 0
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "0"


@pytest.mark.parametrize("cuda", ["untouched", "initialized"])
def test_a_reused_worker_refuses_another_gpu(monkeypatch, cuda):
    """Whether the earlier job started CUDA's driver cannot be read back
    (``torch.cuda.is_available()`` starts it without ``is_initialized()``),
    so the job is refused, naming the reuse, rather than silently left on
    the earlier job's GPU. Nothing is changed."""
    import torch

    from mushin._packing import pin_gpu_round_robin

    _unset_visible_devices(monkeypatch)
    pin_gpu_round_robin(num_gpus=2, job_index=0)
    if cuda == "initialized":
        monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
    with pytest.raises(RuntimeError, match="already ran a job pinned to GPU '0'"):
        pin_gpu_round_robin(num_gpus=2, job_index=1)
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "0"


def test_a_reused_worker_indexes_into_the_original_allocation(monkeypatch):
    """The allocation is the one the earlier pin indexed into, not that
    pin's one device."""
    import mushin._packing as packing
    from mushin._packing import pin_gpu_round_robin

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "4,5,6,7")
    assert pin_gpu_round_robin(num_gpus=4, job_index=1) == 1  # -> "5"
    assert pin_gpu_round_robin(num_gpus=4, job_index=5) == 1  # "5" again
    with pytest.raises(RuntimeError, match="slot 2 is GPU '6'"):
        pin_gpu_round_robin(num_gpus=4, job_index=6)
    assert (packing._ALLOCATION, packing._PINNED) == ("4,5,6,7", "5")


def test_a_variable_changed_since_the_pin_is_an_allocation_again(monkeypatch):
    """Once something else sets the variable, it is no pin of this
    process's: indexed into as before."""
    from mushin._packing import pin_gpu_round_robin

    _unset_visible_devices(monkeypatch)
    pin_gpu_round_robin(num_gpus=2, job_index=0)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2,3")
    assert pin_gpu_round_robin(num_gpus=2, job_index=1) == 1
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "3"


@pytest.mark.parametrize("torch_imported", [True, False])
def test_a_process_that_ran_another_cells_task_is_refused(monkeypatch, torch_imported):
    """That task may have started CUDA's driver (``torch.cuda.is_available()``
    does, leaving ``is_initialized()`` False), which fixes the visible
    devices, so a pin now could silently do nothing. A process without
    torch cannot have started it through torch, and pins."""
    import sys

    import mushin._packing as packing
    from mushin._packing import pin_gpu_round_robin

    _unset_visible_devices(monkeypatch)
    if torch_imported:
        import torch  # noqa: F401
    else:
        monkeypatch.delitem(sys.modules, "torch", raising=False)
    monkeypatch.setattr(packing, "_CELLS_STARTED", 1)  # this cell's own
    assert pin_gpu_round_robin(num_gpus=2, job_index=1) == 1
    _unset_visible_devices(monkeypatch)
    monkeypatch.setattr(packing, "_PINNED", None)
    monkeypatch.setattr(packing, "_CELLS_STARTED", 2)  # and an earlier one
    if torch_imported:
        with pytest.raises(RuntimeError, match="already ran another cell's task"):
            pin_gpu_round_robin(num_gpus=2, job_index=1)
        assert "CUDA_VISIBLE_DEVICES" not in os.environ
    else:
        assert pin_gpu_round_robin(num_gpus=2, job_index=1) == 1


def test_the_runner_counts_the_cells_it_starts_in_a_process(tmp_path, monkeypatch):
    """Counted as each cell's user code starts (``pre_task`` first), and
    not for a cell a resume reuses, which runs none."""
    import mushin._packing as packing
    from mushin import MultiRunMetricsWorkflow, multirun

    seen = []

    class W(MultiRunMetricsWorkflow):
        @staticmethod
        def pre_task(seed):
            seen.append(("pre", packing._CELLS_STARTED))

        @staticmethod
        def task(seed):
            seen.append(("task", packing._CELLS_STARTED))
            return dict(v=float(seed))

    wd = str(tmp_path / "s")
    W().run(seed=multirun([0, 1]), working_dir=wd)
    assert seen == [("pre", 1), ("task", 1), ("pre", 2), ("task", 2)]
    seen.clear()
    W().run(seed=multirun([0, 1, 2]), working_dir=wd, resume=True)
    assert seen == [("pre", 3), ("task", 3)]


def _stop_joblib_workers():
    """Stop loky's reusable workers (as tests/conftest.py does at the end of
    a session): before, so the sweep's workers start with this test's
    environment; after, so no later test runs in a worker a pin changed."""
    import sys

    reusable = sys.modules.get("joblib.externals.loky.reusable_executor")
    executor = getattr(reusable, "_executor", None)
    if executor is not None:
        executor.shutdown(wait=True, kill_workers=True)


@pytest.fixture
def fresh_joblib_workers(monkeypatch):
    import hydra_plugins.hydra_joblib_launcher  # noqa: F401 - declared: must import, not skip

    _unset_visible_devices(monkeypatch)
    _stop_joblib_workers()
    yield
    _stop_joblib_workers()


def test_a_joblib_sweep_runs_later_jobs_in_used_workers(tmp_path, fresh_joblib_workers):
    """loky gives a job to whichever worker is free, so with as many workers
    as jobs, two jobs can still share one: every job after a worker's first
    goes on only on that job's GPU, and is refused, naming the reuse, on
    any other."""
    from mushin import MultiRunMetricsWorkflow, multirun

    class W(MultiRunMetricsWorkflow):
        @staticmethod
        def task(seed):
            from mushin._packing import pin_gpu_round_robin

            try:
                slot = pin_gpu_round_robin(num_gpus=2)
            except RuntimeError as error:
                assert "already ran a job pinned" in str(error), error
                slot = -1
            return dict(pid=float(os.getpid()), slot=float(slot))

    wf = W()
    wf.run(
        seed=multirun(list(range(6))),
        launcher="joblib",
        launcher_config={"n_jobs": 2},
        working_dir=str(tmp_path / "s"),
    )
    ds = wf.to_xarray()
    seeds = [int(s) for s in ds["seed"].values]
    pids = [int(p) for p in ds["pid"].values]
    slots = [int(s) for s in ds["slot"].values]
    # Jobs run in order of their index within a worker; the job index is
    # the seed here.
    first = {}
    for seed, pid, slot in sorted(zip(seeds, pids, slots)):
        if pid not in first:
            first[pid] = seed % 2
            assert slot == seed % 2
        else:
            assert slot == (seed % 2 if seed % 2 == first[pid] else -1)
    assert len(first) < len(seeds)  # some worker ran several jobs


def test_a_later_joblib_sweep_runs_in_the_earlier_ones_workers(
    tmp_path, fresh_joblib_workers
):
    """loky keeps its workers for later sweeps in the same Python process (a
    notebook re-running a cell): a packed sweep after one whose tasks
    imported torch runs in those workers, where a pin is refused rather
    than possibly doing nothing. ``run()`` leaves loky's workers alone."""
    from mushin import MultiRunMetricsWorkflow, multirun

    class Plain(MultiRunMetricsWorkflow):
        @staticmethod
        def task(seed):
            import torch  # noqa: F401 - as a training task's module would

            return dict(pid=float(os.getpid()))

    class Packed(MultiRunMetricsWorkflow):
        @staticmethod
        def task(seed):
            from mushin._packing import pin_gpu_round_robin

            try:
                pin_gpu_round_robin(num_gpus=2)
            except RuntimeError as error:
                assert "already ran another cell's task" in str(error), error
                return dict(pid=float(os.getpid()), refused=1.0)
            return dict(pid=float(os.getpid()), refused=0.0)

    plain, packed = Plain(), Packed()
    for wf, name in ((plain, "a"), (packed, "b")):
        wf.run(
            seed=multirun([0, 1]),
            launcher="joblib",
            launcher_config={"n_jobs": 2},
            working_dir=str(tmp_path / name),
        )
    earlier = {int(p) for p in plain.to_xarray()["pid"].values}
    later = packed.to_xarray()
    reused = [int(p) in earlier for p in later["pid"].values]
    assert any(reused)
    assert [bool(r) for r in later["refused"].values] == reused


def test_pin_gpu_round_robin_exported():
    import mushin
    from mushin import pin_gpu_round_robin

    assert "pin_gpu_round_robin" in mushin.__all__
    assert callable(pin_gpu_round_robin)
