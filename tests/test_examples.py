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


def test_study_mnist_example_runs_on_synthetic(tmp_path):
    import torch
    from study_mnist import run
    from torch.utils.data import DataLoader, TensorDataset

    from mushin.benchmark import BenchmarkResult

    def _loader(seed):
        gg = torch.Generator().manual_seed(seed)
        x = torch.randn(32, 1, 28, 28, generator=gg)
        y = torch.randint(0, 10, (32,), generator=gg)
        return DataLoader(TensorDataset(x, y), batch_size=16)

    result = run(_loader(1), _loader(2), seeds=(0, 1), working_dir=tmp_path)
    assert isinstance(result, BenchmarkResult)
    assert result.data.sizes["seed"] == 2
    assert "accuracy" in result.data.data_vars


def test_compare_llms_demo_example_runs_on_synthetic():
    from compare_llms_demo import run, run_with_scores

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
    # What the guide says of moving off compare_llms (deprecated in 0.22):
    # per-item scores through compare_scores give the comparison it gave.
    with pytest.warns(DeprecationWarning, match=r"^mushin\.llm\.compare_llms"):
        old = run(data)
    pd.testing.assert_frame_equal(result.comparisons, old.comparisons)
    xr.testing.assert_equal(result.data, old.data)


def test_a_corpus_metric_compared_through_a_sweep_gives_what_compare_llms_gave(
    tmp_path,
):
    """The guide's way off compare_llms (deprecated in 0.22) for a metric with
    no per-item scores: a sweep over method and seed, then compare_methods,
    gives the seed-axis comparison compare_llms gave for that metric."""
    from compare_llms_demo import SEEDS, SYSTEMS, build_data, run_corpus_metric
    from torchmetrics.text import CharErrorRate

    from mushin.llm import compare_llms

    table = run_corpus_metric(8, tmp_path)
    with pytest.warns(DeprecationWarning, match=r"^mushin\.llm\.compare_llms"):
        old = compare_llms(
            SYSTEMS, build_data(8), metric=CharErrorRate(), seeds=SEEDS, test="welch"
        ).comparisons
    assert len(table) == len(old) == 1
    shared = [c for c in table.columns if c in old.columns]
    assert {"metric", "p_value", "significant"} <= set(shared)
    pd.testing.assert_frame_equal(
        table[shared].reset_index(drop=True), old[shared].reset_index(drop=True)
    )


def test_train_then_compare_example_gives_what_study_gave(tmp_path):
    """The example the Studies guide shows in place of `Study` (deprecated in
    0.22): the same models, trained in a sweep and compared with
    `mushin.compare`, give the result a `Study` of them gave."""
    import torch
    from train_then_compare import checkpoint, fit, held_out, run

    from mushin import Study

    seeds = [3, 7]
    result = run(tmp_path / "new", held_out(), seeds=seeds)
    assert result.data.sizes == {"method": 2, "seed": 2}
    assert list(result.data["seed"].values) == seeds

    def method(name):
        def train_fn(seed):
            path = checkpoint(str(tmp_path / "study_out"), name, seed)
            path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(fit(name, seed), path)
            return str(path)

        return train_fn

    with pytest.warns(DeprecationWarning, match=r"^Study is deprecated"):
        study = Study(
            {"linear": method("linear"), "mlp": method("mlp")},
            lambda path: torch.load(path, weights_only=False),
            seeds,
            held_out(),
            num_classes=3,
            working_dir=str(tmp_path / "study"),
        )
    old = study.run()
    xr.testing.assert_allclose(result.data, old.data)
    pd.testing.assert_frame_equal(result.comparisons, old.comparisons)


def test_train_then_compare_refuses_a_failed_training_run_then_resumes_it(
    tmp_path, monkeypatch
):
    """As `Study.run` did: a training run that failed under on_error="nan"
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


def test_the_resilience_guides_training_recipe_runs_on_the_example(
    tmp_path, monkeypatch
):
    """The resilience guide's "Training runs, then compare" recipe, run as
    written with `train` from the example the Studies guide shows (as the
    guide says to): every run trains, and each model is saved.

    Regression: unreleased (found in review): the recipe swept methods the
    example does not define, so every run failed."""
    from train_then_compare import train

    page = Path(__file__).resolve().parent.parent / "docs/guides/resilience.md"
    text = page.read_text(encoding="utf-8")
    section = text.split("## Training runs, then compare", 1)[1]
    block = section.split("```python\n", 1)[1].split("\n```", 1)[0]
    placeholder = '"/abs/path/to/checkpoints"'
    assert placeholder in block
    checkpoints = tmp_path / "checkpoints"
    block = block.replace(placeholder, repr(str(checkpoints)))
    monkeypatch.chdir(tmp_path)
    exec(compile(block, str(page), "exec"), {"train": train})
    assert train.workflow.is_complete
    saved = sorted(p.name for p in checkpoints.iterdir())
    assert saved == [f"{m}_seed{s}.pt" for m in ("linear", "mlp") for s in (0, 1, 2)]
