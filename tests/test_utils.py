# Copyright 2023, MASSACHUSETTS INSTITUTE OF TECHNOLOGY
# Subject to FAR 52.227-11 – Patent Rights – Ownership by the Contractor (May 2014).
# SPDX-License-Identifier: MIT

"""Tests for mushin._utils (`load_experiment`, `load_from_checkpoint`,
`original_cwd`) and the `_extras` guards that name the extra to install."""

import argparse
import logging
import re
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf

import mushin
from mushin import _extras
from mushin._utils import (
    Experiment,
    load_experiment,
    load_from_checkpoint,
    original_cwd,
)

LIGHTNING_HINT = 'pip install "mushin-py[lightning]"'


def _write_hydra_cfg(hydra_dir, lr=0.1):
    """Write a minimal .hydra/config.yaml using OmegaConf (alias of load_from_yaml)."""
    hydra_dir.mkdir(parents=True, exist_ok=True)
    cfg = OmegaConf.create({"lr": lr})
    OmegaConf.save(cfg, hydra_dir / "config.yaml")


def _write_metrics(job_dir, acc=0.9):
    """Write a metrics.pt file into job_dir."""
    torch.save({"acc": [acc]}, job_dir / "metrics.pt")


# BUG 2: a single run's working_dir is its own dir, not the parent.
def test_single_run_layout(tmp_path):
    """A plain single run: the Experiment carries its cfg, its metrics, and
    the run's own directory."""
    _write_hydra_cfg(tmp_path / ".hydra", lr=0.1)
    _write_metrics(tmp_path, acc=0.9)

    result = load_experiment(tmp_path)

    assert isinstance(result, Experiment)
    assert float(result.cfg.lr) == pytest.approx(0.1)
    assert "metrics" in result.metrics
    assert result.working_dir == str(tmp_path)


# BUG 1 (P1): a DDP rank config beside .hydra/config.yaml made cfg None.
def test_ddp_layout_reads_the_job_config_not_a_rank_config(tmp_path):
    """HydraDDP writes a rank config beside the job's own .hydra/config.yaml;
    the job's config is the one loaded, and working_dir is the job dir."""
    _write_hydra_cfg(tmp_path / ".hydra", lr=0.42)
    _write_metrics(tmp_path)
    # A DIFFERENT lr in the rank config tells which one was loaded.
    _write_hydra_cfg(tmp_path / ".pl_hydra_rank_1", lr=0.99)

    result = load_experiment(tmp_path)

    assert isinstance(result, Experiment)
    assert float(result.cfg.lr) == pytest.approx(0.42)
    assert result.working_dir == str(tmp_path)


# BUG 2: each multirun job's working_dir is its own subdirectory.
def test_multirun_layout(tmp_path):
    """A multirun root gives one Experiment per job, each with the lr from its
    own config and its own directory (not the shared root)."""
    for i, lr in enumerate([0.01, 0.001]):
        job_dir = tmp_path / str(i)
        job_dir.mkdir()
        _write_hydra_cfg(job_dir / ".hydra", lr=lr)
        _write_metrics(job_dir)

    results = load_experiment(tmp_path)

    assert isinstance(results, list) and len(results) == 2
    assert {e.working_dir: float(e.cfg.lr) for e in results} == pytest.approx(
        {str(tmp_path / "0"): 0.01, str(tmp_path / "1"): 0.001}
    )


def test_a_run_reads_its_metrics_checkpoints_and_config(tmp_path):
    """What a run holds, read back: a metrics file holding more than tensors
    (MetricsCallback saves a non-scalar metric as a NumPy array), every
    checkpoint below the run, by its resolved path, and its config."""
    _write_hydra_cfg(tmp_path / ".hydra", lr=0.1)
    torch.save({"acc": [0.9], "confusion": np.eye(2)}, tmp_path / "metrics.pt")
    (tmp_path / "checkpoints").mkdir()
    ckpt = tmp_path / "checkpoints" / "epoch=0.ckpt"
    ckpt.write_bytes(b"")

    result = load_experiment(tmp_path)

    assert float(result.cfg.lr) == pytest.approx(0.1)
    assert result.ckpts == [str(ckpt.resolve())]
    assert set(result.metrics) == {"metrics"}
    metrics = result.metrics["metrics"]
    assert metrics["acc"] == [0.9]
    np.testing.assert_array_equal(metrics["confusion"], np.eye(2))


def test_a_run_without_a_config_file_has_no_config(tmp_path):
    """A .hydra directory that holds no config.yaml (a run cut short before
    Hydra wrote it) is a run whose cfg is None, not an error."""
    (tmp_path / ".hydra").mkdir()
    (tmp_path / ".hydra" / "overrides.yaml").write_text("[]\n", encoding="utf-8")

    result = load_experiment(tmp_path)

    assert result.cfg is None
    assert result.working_dir == str(tmp_path)


def test_load_experiment_needs_torch_alone_for_a_pt_metrics_file(tmp_path, monkeypatch):
    """A *.pt metrics file needs torch, not Lightning; without torch the
    error says what needed it and how to install it."""
    _write_hydra_cfg(tmp_path / ".hydra")
    _write_metrics(tmp_path, acc=0.5)

    monkeypatch.setitem(sys.modules, "pytorch_lightning", None)  # `import` fails
    assert load_experiment(tmp_path).metrics == {"metrics": {"acc": [0.5]}}

    monkeypatch.setitem(sys.modules, "torch", None)
    with pytest.raises(ImportError) as info:
        load_experiment(tmp_path)
    message = str(info.value)
    assert message.startswith("load_experiment")
    assert "*.pt" in message
    assert "needs torch," in message
    assert LIGHTNING_HINT in message


def test_original_cwd_outside_hydra_returns_process_cwd():
    # No active Hydra run -> falls back to the process working directory.
    assert original_cwd() == Path.cwd()


def test_original_cwd_is_exported():
    assert mushin.original_cwd is original_cwd


def test_original_cwd_uses_hydra_when_available(monkeypatch):
    import mushin._utils as utils

    monkeypatch.setattr(utils, "_hydra_original_cwd", lambda: "/tmp/launch-dir")
    assert original_cwd() == Path("/tmp/launch-dir")


def test_original_cwd_inside_a_run_is_hydras_launch_dir(monkeypatch, tmp_path):
    """Inside a run, the directory Hydra records as the launch dir."""
    from hydra.core.hydra_config import HydraConfig

    launch = str(tmp_path / "launch")
    run = OmegaConf.create({"hydra": {"runtime": {"cwd": launch}}})
    monkeypatch.setattr(HydraConfig.instance(), "cfg", run)
    assert original_cwd() == Path(launch)


def test_original_cwd_refuses_a_launch_dir_that_is_no_path(monkeypatch):
    """A recorded launch dir that is no string raises, naming the key it was
    read from, rather than anchoring paths to it."""
    from hydra.core.hydra_config import HydraConfig

    run = OmegaConf.create({"hydra": {"runtime": {"cwd": 3}}})
    monkeypatch.setattr(HydraConfig.instance(), "cfg", run)
    with pytest.raises(ValueError, match=r"hydra\.runtime\.cwd"):
        original_cwd()


def test_original_cwd_inside_a_run_raises_what_hydra_raises(monkeypatch):
    """Inside a run whose launch dir Hydra cannot give, the error propagates:
    the process cwd there is the job's output dir, the wrong place to anchor
    a path, and falling back to it silently is what `original_cwd` exists to
    prevent."""
    from hydra.core.hydra_config import HydraConfig
    from omegaconf.errors import MissingMandatoryValue

    # A run is active, but its record of the launch dir is missing.
    run = OmegaConf.create({"hydra": {"runtime": {"cwd": "???"}}})
    monkeypatch.setattr(HydraConfig.instance(), "cfg", run)
    with pytest.raises(MissingMandatoryValue, match="cwd"):
        original_cwd()


def test_load_from_checkpoint_missing_weights_key_names_available(tmp_path):
    """A wrong weights_key must raise a real error listing the available keys,
    not a bare AssertionError (stripped entirely under python -O)."""
    import torch

    from mushin._utils import load_from_checkpoint

    ckpt = tmp_path / "m.ckpt"
    torch.save({"state_dict": {"w": torch.zeros(1)}}, ckpt)
    model = torch.nn.Linear(1, 1, bias=False)
    with pytest.raises(KeyError, match="wrong_key.*state_dict"):
        load_from_checkpoint(model, ckpt=ckpt, weights_key="wrong_key")


def test_load_from_checkpoint_missing_model_attr_raises(tmp_path):
    import torch

    from mushin._utils import load_from_checkpoint

    ckpt = tmp_path / "m.ckpt"
    torch.save({"w": torch.zeros(1, 1)}, ckpt)
    model = torch.nn.Linear(1, 1, bias=False)
    # The model's class and the attribute, both named.
    with pytest.raises(AttributeError, match=r"Linear\b.*'no_such_submodule'"):
        load_from_checkpoint(model, ckpt=ckpt, model_attr="no_such_submodule")


def _set_home(monkeypatch, home) -> None:
    """Point ``Path.home()`` at ``home``: through ``HOME`` on POSIX, and
    ``USERPROFILE`` on Windows, where Python reads that and not ``HOME``."""
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))


def test_set_home_moves_path_home_on_every_platform(tmp_path, monkeypatch):
    """What the checkpoint tests below rely on, checked where they run, and
    as Windows reads it (`ntpath`) wherever they run."""
    import ntpath

    _set_home(monkeypatch, tmp_path / "home")
    assert Path.home() == tmp_path / "home"
    assert ntpath.expanduser("~") == str(tmp_path / "home")


def test_load_from_checkpoint_names_the_path_it_was_given(tmp_path, monkeypatch):
    """A missing file was retried under ~/.torch/models, and torch then
    named only that path, one the caller never gave."""
    import torch

    from mushin._utils import load_from_checkpoint

    _set_home(monkeypatch, tmp_path / "home")
    model = torch.nn.Linear(1, 1, bias=False)
    with pytest.raises(FileNotFoundError, match=r"'nope\.pt' not found") as err:
        load_from_checkpoint(model, ckpt="nope.pt")
    assert str(tmp_path / "home" / ".torch" / "models" / "nope.pt") in str(err.value)


def test_load_from_checkpoint_looks_under_torch_models(tmp_path, monkeypatch):
    import torch

    from mushin._utils import load_from_checkpoint

    home = tmp_path / "home"
    (home / ".torch" / "models").mkdir(parents=True)
    torch.save({"weight": torch.full((1, 1), 3.0)}, home / ".torch/models/m.pt")
    _set_home(monkeypatch, home)
    monkeypatch.chdir(tmp_path)  # where no m.pt is
    model = load_from_checkpoint(torch.nn.Linear(1, 1, bias=False), ckpt="m.pt")
    assert model.weight.item() == 3.0


@pytest.mark.parametrize("prefix", ["model", "model."])
def test_weights_key_strip_loads_only_the_weights_under_the_prefix(tmp_path, prefix):
    """The docstring said the prefix is removed from each key; the weights
    without it are left out, as a LightningModule's other weights must be."""
    import torch

    from mushin._utils import load_from_checkpoint

    ckpt = tmp_path / "m.ckpt"
    torch.save(
        {
            "state_dict": {
                "model.weight": torch.full((1, 1), 2.0),
                "model.bias": torch.full((1,), 5.0),
                "head.weight": torch.zeros(3, 3),  # another module's: left out
            }
        },
        ckpt,
    )
    model = load_from_checkpoint(
        torch.nn.Linear(1, 1),
        ckpt=ckpt,
        weights_key="state_dict",
        weights_key_strip=prefix,
    )
    assert (model.weight.item(), model.bias.item()) == (2.0, 5.0)


def _weights(module):
    return {k: v.clone() for k, v in module.state_dict().items()}


def _assert_loaded(module, weights):
    assert module.state_dict().keys() == weights.keys()
    for key, value in module.state_dict().items():
        assert torch.equal(value, weights[key]), key


def _save_as_from_a_gpu(obj, path, monkeypatch):
    """torch.save `obj` with its tensors tagged as on ``cuda:0``, as a
    checkpoint written on a GPU machine is. Read back where it was saved,
    it needs CUDA; read onto the CPU, it does not."""
    with monkeypatch.context() as m:
        m.setattr(torch.serialization, "location_tag", lambda storage: "cuda:0")
        torch.save(obj, path)


def test_load_from_checkpoint_with_no_path_leaves_the_model_as_it_is():
    """No ckpt: the same model, untouched."""
    model = torch.nn.Linear(2, 1)
    before = _weights(model)
    assert load_from_checkpoint(model) is model
    _assert_loaded(model, before)


@pytest.mark.parametrize("strip", ["model", "model."])
def test_load_from_checkpoint_reads_a_lightning_checkpoint(
    tmp_path, monkeypatch, strip
):
    """A checkpoint as Lightning writes one, on a GPU machine: the weights
    under a key, their names under the module's prefix (given with or without
    its dot), beside other modules' and objects that are not tensors. The
    prefixed weights load onto the CPU, and only those."""
    source = torch.nn.Linear(2, 1)
    weights = _weights(source)
    state = {f"model.{k}": v for k, v in weights.items()}
    # Neither is the model's: another module's weight, and one whose name
    # starts with the prefix but not with the prefix and its dot.
    state["loss.pos_weight"] = torch.ones(1)
    state["model_ema.weight"] = torch.zeros(1, 2)
    ckpt = tmp_path / "last.ckpt"
    _save_as_from_a_gpu(
        {"state_dict": state, "hyper_parameters": argparse.Namespace(lr=0.1)},
        ckpt,
        monkeypatch,
    )

    model = torch.nn.Linear(2, 1)
    out = load_from_checkpoint(
        model, ckpt=ckpt, weights_key="state_dict", weights_key_strip=strip
    )

    assert out is model
    _assert_loaded(model, weights)


def test_load_from_checkpoint_loads_a_state_dict_into_the_model(tmp_path):
    """No key, no prefix: the file is the model's state dict."""
    source = torch.nn.Linear(2, 1)
    ckpt = tmp_path / "m.pt"
    torch.save(source.state_dict(), ckpt)
    model = torch.nn.Linear(2, 1)
    assert load_from_checkpoint(model, ckpt=ckpt) is model
    _assert_loaded(model, _weights(source))


def test_load_from_checkpoint_loads_into_the_attribute_named(tmp_path):
    """model_attr: the weights go into that submodule of the model."""

    class Wrapper(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.net = torch.nn.Linear(2, 1)

    source = torch.nn.Linear(2, 1)
    ckpt = tmp_path / "net.pt"
    torch.save(source.state_dict(), ckpt)
    model = Wrapper()
    assert load_from_checkpoint(model, ckpt=ckpt, model_attr="net") is model
    _assert_loaded(model.net, _weights(source))


def test_load_from_checkpoint_reads_a_relative_path_from_the_cwd(tmp_path, monkeypatch):
    """A relative path that exists is read where it is, not looked up in
    the model cache below the home directory."""
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("USERPROFILE", str(tmp_path / "home"))
    monkeypatch.chdir(tmp_path)
    source = torch.nn.Linear(2, 1)
    torch.save(source.state_dict(), "m.pt")
    model = torch.nn.Linear(2, 1)
    load_from_checkpoint(model, ckpt="m.pt")
    _assert_loaded(model, _weights(source))


def test_load_from_checkpoint_falls_back_to_the_model_cache(
    tmp_path, monkeypatch, caplog
):
    """A path that does not exist is looked up in ~/.torch/models, and the
    log names the file read."""
    home = tmp_path / "home"
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    (tmp_path / "elsewhere").mkdir()
    monkeypatch.chdir(tmp_path / "elsewhere")
    cache = home / ".torch" / "models"
    cache.mkdir(parents=True)
    source = torch.nn.Linear(2, 1)
    torch.save(source.state_dict(), cache / "m.pt")

    model = torch.nn.Linear(2, 1)
    with caplog.at_level(logging.INFO, logger="mushin._utils"):
        load_from_checkpoint(model, ckpt="m.pt")

    _assert_loaded(model, _weights(source))
    assert str(cache / "m.pt") in caplog.text


def test_load_from_checkpoint_needs_torch_alone(tmp_path, monkeypatch):
    """A checkpoint needs torch, not Lightning; without torch the error says
    what needed it and how to install it."""
    source = torch.nn.Linear(2, 1)
    ckpt = tmp_path / "m.pt"
    torch.save(source.state_dict(), ckpt)

    monkeypatch.setitem(sys.modules, "pytorch_lightning", None)  # `import` fails
    model = torch.nn.Linear(2, 1)
    load_from_checkpoint(model, ckpt=ckpt)
    _assert_loaded(model, _weights(source))

    monkeypatch.setitem(sys.modules, "torch", None)
    with pytest.raises(ImportError) as info:
        load_from_checkpoint(model, ckpt=ckpt)
    message = str(info.value)
    assert re.match(r"load_from_checkpoint needs torch\b", message), message
    assert LIGHTNING_HINT in message


def test_require_lightning_names_what_needs_each_module_and_the_extra(monkeypatch):
    """The guard's message: what needs the modules, each module by its
    name, and the install line; the failed import is its cause."""
    monkeypatch.setitem(sys.modules, "pytorch_lightning", None)
    with pytest.raises(ImportError) as info:
        _extras.require_lightning("HydraDDP")
    message = str(info.value)
    assert message.startswith("HydraDDP needs ")
    for module in _extras.LIGHTNING_MODULES:
        assert re.search(rf"\b{module}\b", message), message
    assert LIGHTNING_HINT in message
    assert isinstance(info.value.__cause__, ImportError)


def test_require_eval_raises_the_message_it_is_given(monkeypatch):
    """The `eval` guard raises the caller's message (which names the extra)
    as it is, with the failed import as its cause."""
    monkeypatch.setitem(sys.modules, "scipy", None)
    message = 'compare needs the eval extra: pip install "mushin-py[eval]"'
    with pytest.raises(ImportError) as info:
        _extras.require_eval(message)
    assert str(info.value) == message
    assert isinstance(info.value.__cause__, ImportError)


def test_load_experiment_raises_for_a_config_it_cannot_read(tmp_path):
    """A run whose config.yaml holds no config (cut short, damaged) is not
    loaded as a run without one: the error names the file."""
    from mushin._hydra import YamlReadError

    for i in range(2):
        _write_hydra_cfg(tmp_path / str(i) / ".hydra", lr=0.1)
        _write_metrics(tmp_path / str(i))
    broken = tmp_path / "1" / ".hydra" / "config.yaml"
    broken.write_text("lr: [0.1", encoding="utf-8")
    with pytest.raises(YamlReadError, match=re.escape(str(broken))):
        load_experiment(tmp_path)


def test_load_experiment_missing_path_raises_filenotfound(tmp_path):
    with pytest.raises(FileNotFoundError, match="nope"):
        load_experiment(tmp_path / "nope")
