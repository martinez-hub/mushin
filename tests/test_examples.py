import importlib
from pathlib import Path

import pandas as pd
import pytest
import xarray as xr


@pytest.mark.usefixtures("cleandir")
@pytest.mark.parametrize(
    ("module", "axis", "values"),
    [
        pytest.param("sweep_to_dataset", "lr", "LEARNING_RATES", id="sweep_to_dataset"),
        # The framework-agnostic sweep layer wraps a scikit-learn model (no torch).
        pytest.param("sklearn_sweep", "C", "C_VALUES", id="sklearn_sweep"),
    ],
)
def test_build_dataset_returns_labeled_grid(module, axis, values):
    ex = importlib.import_module(module)

    ds = ex.build_dataset()

    # dims are the swept parameters; data var is the returned metric
    assert set(ds.dims) == {axis, "seed"}
    assert ds.sizes == {axis: len(getattr(ex, values)), "seed": len(ex.SEEDS)}
    assert "accuracy" in ds.data_vars
    # accuracy is a probability in [0, 1]
    assert float(ds["accuracy"].min()) >= 0.0
    assert float(ds["accuracy"].max()) <= 1.0


@pytest.mark.usefixtures("cleandir")
def test_main_writes_plot():
    import sweep_to_dataset as ex

    ex.main()
    assert Path("sweep_accuracy.png").exists()


def test_compare_classifiers_example_runs_on_synthetic():
    import torch
    from compare_classifiers import run
    from torch.utils.data import DataLoader, TensorDataset

    from mushin.benchmark import BenchmarkResult

    g = torch.Generator().manual_seed(0)
    x = torch.randn(32, 1, 28, 28, generator=g)
    y = torch.randint(0, 10, (32,), generator=g)
    loader = DataLoader(TensorDataset(x, y), batch_size=16)

    result = run(loader, loader, seeds=(0, 1))
    assert isinstance(result, BenchmarkResult)
    assert result.data.sizes["seed"] == 2
    assert "accuracy" in result.data.data_vars


def test_compare_llms_demo_example_runs_on_synthetic():
    from compare_llms_demo import SEEDS, run_with_scores

    from mushin.benchmark import BenchmarkResult

    data = [
        {"input": i, "reference": "even" if i % 2 == 0 else "odd"} for i in range(8)
    ]
    result = run_with_scores(data)
    assert isinstance(result, BenchmarkResult)
    assert "score" in result.data.data_vars
    # The demo must actually demonstrate significance: seed-varying systems give
    # real (non-NaN) p-values, not a masked zero-variance result.
    assert not result.comparisons["p_value"].isna().any()
    assert bool(result.comparisons["significant"].iloc[0])
    # The runs carry the seeds the systems were given, not 0, 1, ....
    assert result.data["seed"].values.tolist() == list(SEEDS)


def test_a_corpus_metric_is_compared_across_seeds_through_a_sweep(tmp_path):
    """The guide's way to compare a metric with no per-item scores: a sweep
    over method and seed whose task returns it, then compare_methods, is
    Welch's test over the metric of each run."""
    from compare_llms_demo import SEEDS, SYSTEMS, build_data, run_corpus_metric
    from scipy.stats import ttest_ind
    from torchmetrics.functional.text import char_error_rate

    (row,) = run_corpus_metric(8, tmp_path).itertuples()
    data = build_data(8)
    inputs = [example["input"] for example in data]
    references = [example["reference"] for example in data]
    rates = {
        name: [float(char_error_rate(run(inputs, s), references)) for s in SEEDS]
        for name, run in SYSTEMS.items()
    }
    assert row.metric == "char_error_rate"
    a, b = rates[row.method_a], rates[row.method_b]
    assert row.mean_diff == pytest.approx(sum(a) / len(a) - sum(b) / len(b))
    assert row.p_value == pytest.approx(ttest_ind(a, b, equal_var=False).pvalue)
    assert "item_diff" not in row._fields  # no per-item scores to resample


def test_train_then_compare_example_compares_the_models_it_trained(tmp_path):
    """The example the "Train, then compare" guide shows: the models its sweep
    trained and saved give the result `mushin.compare` gives on the same models
    trained here, with each score labelled by the seed that trained it."""
    from train_then_compare import METHODS, NUM_CLASSES, fit, held_out, run

    import mushin

    seeds = [3, 7]
    result = run(tmp_path, held_out(), seeds=seeds)
    assert result.data.sizes == {"method": 2, "seed": 2}
    assert list(result.data["seed"].values) == seeds

    models = {name: [fit(name, seed) for seed in seeds] for name in METHODS}
    expected = mushin.compare(models, held_out(), num_classes=NUM_CLASSES)
    xr.testing.assert_allclose(result.data, expected.data.assign_coords(seed=seeds))
    pd.testing.assert_frame_equal(result.comparisons, expected.comparisons)


def test_train_then_compare_refuses_a_failed_training_run_then_resumes_it(
    tmp_path, monkeypatch
):
    """A training run that failed under on_error="nan"
    saved no model, so the example refuses to compare rather than compare the
    methods on the seeds that trained; resume=True then trains only that run,
    and gives what one clean run gives."""
    import torch
    from train_then_compare import held_out, run

    from mushin.benchmark import IncompleteSweepError

    save = torch.save

    def save_except_one(obj, path, *args, **kwargs):
        # torch's, not the example's: patching the example's own code would
        # change its code identity, so resume would retrain every run.
        if Path(path).name == "mlp_seed7.pt":
            raise OSError("disk full")
        return save(obj, path, *args, **kwargs)

    monkeypatch.setattr(torch, "save", save_except_one)
    with pytest.raises(IncompleteSweepError, match=r"^1 training run\(s\) failed"):
        run(tmp_path / "out", held_out(), seeds=[3, 7], on_error="nan")
    monkeypatch.undo()

    checkpoints = tmp_path / "out" / "checkpoints"
    trained = {p.name: p.stat().st_mtime_ns for p in checkpoints.iterdir()}
    assert sorted(trained) == ["linear_seed3.pt", "linear_seed7.pt", "mlp_seed3.pt"]

    result = run(tmp_path / "out", held_out(), seeds=[3, 7], resume=True)
    assert {p.name: p.stat().st_mtime_ns for p in checkpoints.iterdir()} == {
        **trained,
        "mlp_seed7.pt": (checkpoints / "mlp_seed7.pt").stat().st_mtime_ns,
    }
    clean = run(tmp_path / "clean", held_out(), seeds=[3, 7])
    xr.testing.assert_allclose(result.data, clean.data)
    pd.testing.assert_frame_equal(result.comparisons, clean.comparisons)


def test_segmentation_demo_example_runs_on_synthetic():
    import torch
    from segmentation_demo import run
    from torch.utils.data import DataLoader, TensorDataset

    from mushin.benchmark import BenchmarkResult

    g = torch.Generator().manual_seed(2)
    N, C, H, W, num_classes = 8, 3, 8, 8, 4
    x = torch.randn(N, C, H, W, generator=g)
    masks = torch.randint(0, num_classes, (N, H, W), generator=g)
    loader = DataLoader(TensorDataset(x, masks), batch_size=4)

    result = run(loader, in_channels=C, num_classes=num_classes, seeds=(0, 1))
    assert isinstance(result, BenchmarkResult)
    assert result.data.sizes["seed"] == 2
    assert "miou" in result.data.data_vars


def test_parallel_sweep_runs_out_of_process(tmp_path):
    # The parallel example must actually run OUT OF PROCESS (joblib/loky), as a
    # user would invoke it — a subprocess run, so the loky workers pickle the
    # decorated task cleanly (matching real usage, not an in-process import).
    import subprocess
    import sys

    import hydra_plugins.hydra_joblib_launcher  # noqa: F401 - declared: must import, not skip

    repo = Path(__file__).resolve().parent.parent
    result = subprocess.run(
        [sys.executable, str(repo / "examples" / "parallel_sweep.py")],
        capture_output=True,
        text=True,
        cwd=tmp_path,
    )
    assert result.returncode == 0, result.stderr[-2000:]
    assert "Dimensions" in result.stdout  # it printed the labeled xarray dataset
