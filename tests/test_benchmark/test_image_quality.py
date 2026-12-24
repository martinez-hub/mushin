# Copyright 2023, MASSACHUSETTS INSTITUTE OF TECHNOLOGY
# SPDX-License-Identifier: MIT
import pytest
import torch


def test_image_quality_missing_extra_raises(monkeypatch):
    # Force the optional LPIPS construction to fail and assert the clear missing-
    # extra error, regardless of whether the extra is installed. Patch the submodule
    # the battery imports from (torchmetrics.image.lpip) — the top-level
    # torchmetrics.image namespace lacks the attribute when lpips is absent.
    import torchmetrics.image.lpip as tmi_lpip

    class _Boom:
        def __init__(self, *a, **k):
            raise ImportError("simulated missing lpips")

    monkeypatch.setattr(tmi_lpip, "LearnedPerceptualImagePatchSimilarity", _Boom)

    from mushin.benchmark._metrics import image_quality_battery

    with pytest.raises(ImportError, match=r"mushin-py\[image\]"):
        image_quality_battery()


def test_image_quality_battery_end_to_end(alexnet_weights):
    pytest.importorskip("torchvision")
    pytest.importorskip("lpips")
    from torch.utils.data import DataLoader, TensorDataset

    from mushin.benchmark import BenchmarkResult, compare

    g = torch.Generator().manual_seed(0)
    # MS-SSIM needs images large enough for its 5 scales; 256x256 is safe. Use a
    # near (not exact) reconstruction so PSNR stays finite (identical -> inf).
    ref = torch.rand(2, 3, 256, 256, generator=g)
    gen = (ref + 0.01 * torch.randn(2, 3, 256, 256, generator=g)).clamp(0, 1)
    loader = DataLoader(TensorDataset(gen, ref), batch_size=2)

    class _Recon(torch.nn.Module):
        def forward(self, x):
            return x  # returns the "generated" image; target is the reference

    result = compare(
        methods={"m": [_Recon() for _ in range(3)]},
        data=loader,
        task="image_quality",
    )
    assert isinstance(result, BenchmarkResult)
    for name in ["ssim", "psnr", "ms_ssim", "lpips"]:
        assert name in result.data

    import math

    def val(name):
        return float(result.data[name].sel({"method": "m"}).values.ravel()[0])

    # All finite (a near, not exact, reconstruction keeps psnr finite), and the
    # near-perfect reconstruction scores high on similarity / low on lpips.
    for name in ["ssim", "psnr", "ms_ssim", "lpips"]:
        assert math.isfinite(val(name))
    assert val("ssim") > 0.9
    assert val("ms_ssim") > 0.9
    assert val("lpips") < 0.05


def _shipped_lpips_weights(net="alex"):
    """The weights torchmetrics ships for its LPIPS network, read in full."""
    from pathlib import Path

    from torchmetrics.functional.image import lpips

    path = Path(lpips.__file__).parent / "lpips_models" / f"{net}.pth"
    return torch.load(path, map_location="cpu", weights_only=False)


def _images():
    g = torch.Generator().manual_seed(0)
    ref = torch.rand(2, 3, 64, 64, generator=g)
    gen = (ref + 0.05 * torch.randn(2, 3, 64, 64, generator=g)).clamp(0, 1)
    return gen, ref


def test_the_lpips_metric_is_torchmetrics_own_with_its_shipped_weights(
    monkeypatch, alexnet_weights
):
    """The battery's LPIPS is torchmetrics' metric, its network torchmetrics'
    class holding the weights torchmetrics ships, and is the metric
    torchmetrics builds itself where it can read them (any torch before 2.6,
    whose ``torch.load`` read in full by default; played here on any torch):
    the same network, in the same mode, with the same parameters trainable
    (torchmetrics 1.0 leaves the linear layers trainable, later releases
    freeze them), and the same scores."""
    pytest.importorskip("torchvision")
    from torchmetrics.functional.image import lpips
    from torchmetrics.image import lpip

    from mushin.benchmark._metrics import _lpips

    built = _lpips(normalize=True)
    assert lpip._NoTrainLpips is lpips._NoTrainLpips
    assert type(built) is lpip.LearnedPerceptualImagePatchSimilarity
    assert type(built.net) is lpips._NoTrainLpips
    assert not built.net.training
    state = built.net.state_dict()
    for key, value in _shipped_lpips_weights().items():
        assert torch.equal(state[key], value), key

    load = torch.load

    def in_full(f, *args, **kwargs):
        kwargs["weights_only"] = False
        return load(f, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(torch, "load", in_full)
        own = lpip.LearnedPerceptualImagePatchSimilarity(normalize=True)
    assert state.keys() == own.net.state_dict().keys()
    for key, value in own.net.state_dict().items():
        assert torch.equal(state[key], value), key
    assert built.net.training == own.net.training
    assert {name: p.requires_grad for name, p in built.net.named_parameters()} == {
        name: p.requires_grad for name, p in own.net.named_parameters()
    }
    gen, ref = _images()
    built.update(gen, ref)
    own.update(gen, ref)
    assert torch.equal(built.compute(), own.compute())


def test_the_lpips_metric_builds_where_torch_refuses_its_shipped_weights(
    monkeypatch, alexnet_weights
):
    """Under torch 2.16, which refuses a checkpoint in the format from before
    torch 1.6 under ``weights_only=True`` (``torch.load``'s default), the
    image_quality battery still builds its LPIPS and scores with it. Torch's
    refusal is played here on any torch, so every leg checks it.

    Regression: torchmetrics (to 1.9.0, the newest) ships its LPIPS weights in
    that format and reads them with the default, so on torch 2.16 the metric
    raised UnpicklingError as it was built, and the battery failed."""
    import pickle
    import zipfile

    pytest.importorskip("torchvision")
    from torchmetrics.image import lpip

    from mushin.benchmark._metrics import _image_quality_battery

    load = torch.load

    def refusing(f, *args, weights_only=None, **kwargs):
        if weights_only is not False and not zipfile.is_zipfile(f):
            raise pickle.UnpicklingError(
                "Cannot use ``weights_only=True`` with a checkpoint that is not "
                "in the zipfile format"
            )
        return load(f, *args, weights_only=weights_only, **kwargs)

    monkeypatch.setattr(torch, "load", refusing)
    with pytest.raises(pickle.UnpicklingError):
        lpip.LearnedPerceptualImagePatchSimilarity(normalize=True)
    metric = _image_quality_battery()["lpips"]
    state = metric.net.state_dict()
    for key, value in _shipped_lpips_weights().items():
        assert torch.equal(state[key], value), key
    gen, ref = _images()
    metric.update(gen, ref)
    assert 0 < float(metric.compute()) < 0.5


def test_the_lpips_build_puts_torchmetrics_network_class_back_when_it_fails():
    """A build that raises (here, a backbone torchmetrics does not have)
    leaves torchmetrics' own network class where its metric looks it up."""
    pytest.importorskip("torchvision")
    from torchmetrics.functional.image import lpips
    from torchmetrics.image import lpip

    from mushin.benchmark._metrics import _lpips

    with pytest.raises(ValueError, match="net_type"):
        _lpips(net_type="resnet")
    assert lpip._NoTrainLpips is lpips._NoTrainLpips
