import torch
from torch.utils.data import DataLoader, TensorDataset

from _study_checkpoints import loader as _loader
from _study_checkpoints import save_models as _save
from mushin import Study
from mushin.benchmark import BenchmarkResult


def test_from_checkpoints_runs_and_compares(tmp_path):
    ckpts = _save(tmp_path, ["m1", "m2"])
    study = Study.from_checkpoints(
        checkpoints=ckpts,
        load_fn=lambda p: torch.load(p, weights_only=False),
        data=_loader(),
        num_classes=3,
        test="welch",
    )
    result = study.run()
    assert isinstance(result, BenchmarkResult)
    assert result.data.sizes == {"method": 2, "seed": 2}
    assert study.checkpoints == ckpts
    assert study.working_dir is None


def test_training_study_requires_seeds_at_construction(tmp_path):
    """`seeds=None` is only for `from_checkpoints`: with `methods` it fails
    when the Study is built, before `run()` writes anything."""
    import pytest

    with pytest.raises(TypeError):
        Study(
            {"m": lambda seed: "x"}, lambda p: p, None, None, working_dir=str(tmp_path)
        )
    assert list(tmp_path.iterdir()) == []


def test_from_checkpoints_builds_a_subclass_through_its_init(tmp_path):
    """`from_checkpoints` constructs `cls`, so a subclass's `__init__` runs,
    with `methods` and `seeds` None."""

    class Sub(Study):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.marker = True

    study = Sub.from_checkpoints(
        _save(tmp_path, ["m1", "m2"]),
        load_fn=lambda p: torch.load(p, weights_only=False),
        data=_loader(),
        num_classes=3,
    )
    assert type(study) is Sub and study.marker
    assert study._methods is None and study._seeds is None
    assert study.working_dir is None


def test_from_checkpoints_rejects_empty():
    import pytest

    with pytest.raises(ValueError, match="must not be empty"):
        Study.from_checkpoints({}, load_fn=lambda p: p, data=None, num_classes=2)


def test_full_motion_trains_then_compares(tmp_path):
    # train_fn just instantiates and saves a tiny model (no real training needed
    # to exercise the plumbing) and returns its checkpoint path.
    def make_train(name):
        def train(seed):
            torch.manual_seed(hash((name, seed)) % 1000)
            p = tmp_path / f"{name}_seed{seed}_raw.pt"
            torch.save(torch.nn.Linear(4, 3), p)
            return str(p)

        return train

    # Use non-arange seeds (5, 9, 17) so the seed coordinate bug is detectable:
    # with seeds=[0,1,2] the bug is hidden because arange(3) coincides with real seeds.
    explicit_seeds = [5, 9, 17]
    study = Study(
        methods={"m1": make_train("m1"), "m2": make_train("m2")},
        load_fn=lambda p: torch.load(p, weights_only=False),
        seeds=explicit_seeds,
        data=_loader(),
        num_classes=3,
        test="welch",
        working_dir=str(tmp_path / "run"),
    )
    result = study.run()

    assert isinstance(result, BenchmarkResult)
    assert result.data.sizes == {"method": 2, "seed": 3}
    assert set(study.checkpoints) == {"m1", "m2"}
    assert all(len(v) == 3 for v in study.checkpoints.values())
    # full-motion run records the resolved working directory (not left as the input)
    assert study.working_dir == str((tmp_path / "run").resolve())
    # seed coordinate must carry the real seed values, not arange(n_seeds)
    assert result.data.coords["seed"].values.tolist() == explicit_seeds


def test_study_on_error_nan_raises_incomplete_sweep(tmp_path):
    """A training sweep requested with on_error="nan" whose train_fn fails for one
    seed must surface as IncompleteSweepError from Study.run (the gate lives in
    run_training_sweep), never a silently-compared partial result."""
    import pytest

    from mushin.benchmark import IncompleteSweepError

    def make_train(name):
        def train(seed):
            if name == "m1" and seed == 9:
                raise RuntimeError("boom")
            torch.manual_seed(hash((name, seed)) % 1000)
            p = tmp_path / f"{name}_seed{seed}_raw.pt"
            torch.save(torch.nn.Linear(4, 3), p)
            return str(p)

        return train

    study = Study(
        methods={"m1": make_train("m1"), "m2": make_train("m2")},
        load_fn=lambda p: torch.load(p, weights_only=False),
        seeds=[5, 9],
        data=_loader(),
        num_classes=3,
        test="welch",
        working_dir=str(tmp_path / "run"),
        on_error="nan",
    )
    with pytest.raises(IncompleteSweepError):
        study.run()


def test_study_default_on_error_raise_propagates(tmp_path):
    """Default on_error="raise" is unchanged: the train_fn's own exception
    propagates (not swallowed into an IncompleteSweepError)."""
    import pytest

    def make_train(name):
        def train(seed):
            if name == "m1" and seed == 9:
                raise RuntimeError("boom")
            torch.manual_seed(hash((name, seed)) % 1000)
            p = tmp_path / f"{name}_seed{seed}_raw.pt"
            torch.save(torch.nn.Linear(4, 3), p)
            return str(p)

        return train

    study = Study(
        methods={"m1": make_train("m1"), "m2": make_train("m2")},
        load_fn=lambda p: torch.load(p, weights_only=False),
        seeds=[5, 9],
        data=_loader(),
        num_classes=3,
        test="welch",
        working_dir=str(tmp_path / "run"),
    )
    with pytest.raises(RuntimeError, match="boom"):
        study.run()


class _PerfectSegmenter(torch.nn.Module):
    """Returns logits that perfectly reproduce the provided mask (clamped to num_classes)."""

    def __init__(self, x_ref, masks_ref):
        super().__init__()
        self._m = {tuple(xi.flatten().tolist()): mi for xi, mi in zip(x_ref, masks_ref)}

    def forward(self, xb):
        out = []
        for xi in xb:
            m = self._m[tuple(xi.flatten().tolist())].clamp(max=2)
            out.append(torch.nn.functional.one_hot(m, 3).permute(2, 0, 1).float() * 10)
        return torch.stack(out)


def test_study_forwards_ignore_index_for_segmentation(tmp_path):
    x = torch.randn(8, 1, 8, 8)
    masks = torch.randint(0, 3, (8, 8, 8))
    masks[:, 0, 0] = 255  # void pixels at (0,0)
    loader = DataLoader(TensorDataset(x, masks), batch_size=4)

    ckpts = {}
    for name in ("a", "b"):
        paths = []
        for s in range(2):
            p = tmp_path / f"{name}_{s}.pt"
            torch.save(_PerfectSegmenter(x, masks), p)
            paths.append(str(p))
        ckpts[name] = paths

    study = Study.from_checkpoints(
        checkpoints=ckpts,
        load_fn=lambda p: torch.load(p, weights_only=False),
        data=loader,
        task="segmentation",
        num_classes=3,
        test="welch",
        ignore_index=255,
    )
    result = study.run()
    assert float(result.data["pixel_acc"].mean()) == 1.0


def test_study_from_checkpoints_accepts_task_object(tmp_path):
    import torch
    from torch.utils.data import DataLoader, TensorDataset
    from torchmetrics.classification import MulticlassAccuracy

    from mushin import Study
    from mushin.benchmark._tasks import Task

    g = torch.Generator().manual_seed(0)
    x = torch.randn(32, 4, generator=g)
    y = torch.randint(0, 3, (32,), generator=g)
    data = DataLoader(TensorDataset(x, y), batch_size=16)

    def load_fn(_path):
        return torch.nn.Linear(4, 3)

    task = Task(
        battery=lambda num_classes, ignore_index=None: {
            "accuracy": MulticlassAccuracy(num_classes=num_classes, average="micro")
        },
        predict_fn=lambda model, x: (
            model(x).argmax(dim=-1),
            model(x).softmax(dim=-1),
        ),
    )
    study = Study.from_checkpoints(
        checkpoints={"m": ["a.ckpt", "b.ckpt", "c.ckpt"]},
        load_fn=load_fn,
        data=data,
        num_classes=3,
        task=task,
    )
    result = study.run()
    assert "accuracy" in result.data


def test_from_checkpoints_classless_task_no_num_classes(tmp_path):
    # Classless tasks (requires_num_classes=False) must run through Study WITHOUT a
    # num_classes argument — it now defaults to None and is forwarded to compare().
    import torch
    from torch.utils.data import DataLoader, TensorDataset

    from mushin import Study

    g = torch.Generator().manual_seed(0)
    x = torch.randn(16, 1, generator=g)
    y = x[:, 0] * 2.0 + 1.0
    data = DataLoader(TensorDataset(x, y), batch_size=8)

    class _Affine(torch.nn.Module):
        def forward(self, t):
            return t[:, 0] * 2.0 + 1.0

    study = Study.from_checkpoints(
        checkpoints={"m": ["a", "b", "c"]},
        load_fn=lambda _p: _Affine(),
        data=data,
        task="regression",  # no num_classes passed
    )
    result = study.run()
    assert "mse" in result.data


def test_evaluate_checkpoints_loads_models_lazily(monkeypatch):
    """A 10-method x 20-seed study must not hold 200 models in RAM at once:
    checkpoints load on access inside compare's per-model loop."""
    import mushin.benchmark as bench
    from mushin.study._load import evaluate_checkpoints

    loaded = []

    def load_fn(p):
        loaded.append(p)
        return f"model-{p}"

    def fake_compare(methods, **kwargs):
        assert loaded == []  # nothing loaded before compare iterates
        assert methods["a"][1] == "model-p1"
        assert loaded == ["p1"]  # loading happens on access, one at a time
        return "RESULT"

    monkeypatch.setattr(bench, "compare", fake_compare)
    out = evaluate_checkpoints(
        {"a": ["p0", "p1"]}, load_fn, data=None, task="classification"
    )
    assert out == "RESULT"


def test_study_threads_custom_metrics_and_correction(tmp_path):
    """Custom-output/custom-battery researchers must be able to use Study:
    predict_fn/metrics/prob_metrics/correction all reach compare()."""
    import torchmetrics

    class _Spy(torchmetrics.Metric):
        def __init__(self):
            super().__init__()
            self.add_state("n", default=torch.tensor(0), dist_reduce_fx="sum")
            self.dtypes = []

        def update(self, preds, target):
            self.dtypes.append(preds.dtype)
            self.n += 1

        def compute(self):
            return torch.tensor(0.5)

    spies = []

    def fresh_battery_metric():
        s = _Spy()
        spies.append(s)
        return s

    spy = fresh_battery_metric()
    ckpts = _save(tmp_path, ["m1", "m2"])
    study = Study.from_checkpoints(
        ckpts,
        load_fn=lambda p: torch.load(p, weights_only=False),
        data=_loader(),
        num_classes=3,
        metrics={"probspy": spy},
        prob_metrics=frozenset({"probspy"}),
        correction="none",
    )
    result = study.run()
    assert isinstance(result, BenchmarkResult)
    assert all(dt.is_floating_point for dt in spy.dtypes)  # probs routed
    df = result.comparisons
    assert (df["p_corrected"].fillna(-1) == df["p_value"].fillna(-1)).all()


def test_method_names_that_share_a_label_are_refused_before_any_training(tmp_path):
    import pytest

    trained = []

    def train(seed):
        trained.append(seed)
        raise AssertionError("trained before the names were checked")

    study = Study(
        {"m": train, "m\x00": train},
        load_fn=lambda p: p,
        seeds=[0, 1],
        data=_loader(),
        num_classes=3,
        working_dir=str(tmp_path / "run"),
    )
    with pytest.raises(ValueError, match=r"'m' and 'm\\x00' become 'm'"):
        study.run()
    assert trained == []
    assert not (tmp_path / "run").exists()


def test_a_misconfigured_comparison_is_refused_before_any_training(tmp_path):
    """compare refuses these before evaluating any model; Study used to reach
    it only after training every method on every seed."""
    import pytest

    trained = []

    def train(seed):
        trained.append(seed)
        raise AssertionError("trained before the comparison was checked")

    cases = [
        ({"test": "wilcoxn"}, ValueError, "unknown test"),
        ({"correction": "holmes"}, ValueError, "unknown correction"),
        ({"task": "no_such_task"}, ValueError, "not a registered task"),
        ({"num_classes": None}, ValueError, "num_classes"),
        ({"prob_metrics": frozenset({"nope"})}, ValueError, "prob_metrics"),
        ({"data": iter(_loader())}, TypeError, "re-iterable"),
        # A confidence level passed as alpha, never checked before.
        ({"alpha": 95}, ValueError, "alpha must be a significance level"),
    ]
    for override, error, message in cases:
        kwargs = {"num_classes": 3, "data": _loader()} | override
        study = Study(
            {"m1": train, "m2": train},
            load_fn=lambda p: p,
            seeds=[0, 1],
            working_dir=str(tmp_path / "run"),
            **kwargs,
        )
        with pytest.raises(error, match=message):
            study.run()
    assert trained == []
    assert not (tmp_path / "run").exists()


def _saving_train(tmp_path, name):
    def train(seed):
        torch.manual_seed(hash((name, seed)) % 1000)
        p = tmp_path / f"{name}_seed{seed}_raw.pt"
        torch.save(torch.nn.Linear(4, 3), p)
        return str(p)

    return train


def _study(tmp_path, **kwargs):
    return Study(
        methods={
            "m1": _saving_train(tmp_path, "m1"),
            "m2": _saving_train(tmp_path, "m2"),
        },
        load_fn=lambda p: torch.load(p, weights_only=False),
        seeds=[5, 9],
        data=_loader(),
        num_classes=3,
        test="welch",
        **kwargs,
    )


def test_a_study_given_no_working_dir_records_the_one_its_sweep_ran_in(cleandir):
    """Given none, a Study trains in a new ``multirun/<date>/<time>``
    directory, Hydra's for a sweep given none: the sweep, its checkpoints
    and ``study.working_dir`` are that directory, which reloads.

    Regression: ``working_dir`` named the current directory, which held no
    sweep (a reload raised FileNotFoundError); the sweep ran in Hydra's
    timestamped directory, and the checkpoints went to the current
    directory's ``study_checkpoints/``, which every such Study run there
    shared, the next one's moved over the last one's."""
    import re
    from pathlib import Path

    from mushin.workflows import MultiRunMetricsWorkflow

    study = _study(cleandir)
    study.run()
    wd = Path(study.working_dir)
    assert wd.is_absolute()
    relative = wd.relative_to(cleandir.resolve()).as_posix()
    assert re.fullmatch(
        r"multirun/\d{4}-\d{2}-\d{2}/\d{2}-\d{2}-\d{2}(_\d+)?", relative
    )
    assert (wd / "multirun.yaml").is_file()
    assert not (cleandir / "study_checkpoints").exists()
    paths = [Path(p) for ps in study.checkpoints.values() for p in ps]
    assert paths and all(p.parent == wd / "study_checkpoints" for p in paths)
    assert all(p.is_file() for p in paths)
    reloaded = MultiRunMetricsWorkflow().load_from_dir(wd, "mushin_metrics.json")
    assert reloaded.is_complete
    # A second Study, given none either, trains in a directory of its own:
    # it keeps the first's checkpoints as they were.
    before = {p: p.read_bytes() for p in paths}
    second = _study(cleandir)
    second.run()
    assert second.working_dir != study.working_dir
    assert {p: p.read_bytes() for p in paths} == before


def test_two_studies_started_within_one_second_take_two_directories(
    cleandir, monkeypatch
):
    import time

    from mushin.study._study import _fresh_sweep_dir

    frozen = time.localtime()
    monkeypatch.setattr(time, "localtime", lambda *args: frozen)
    first, second, third = (_fresh_sweep_dir() for _ in range(3))
    assert second == first.with_name(f"{first.name}_2")
    assert third == first.with_name(f"{first.name}_3")
    assert all(d.is_dir() for d in (first, second, third))


def test_a_study_resumed_without_a_working_dir_is_refused_before_training(cleandir):
    """A Study given no `working_dir` trains in a new directory each run,
    so there is nothing for ``resume=True`` to resume: refused before any
    training or directory, as `run()` refuses ``resume=True`` without one."""
    import pytest

    trained = []

    def train(seed):
        trained.append(seed)
        return None

    study = Study(
        methods={"m1": train, "m2": train},
        load_fn=lambda p: p,
        seeds=[5, 9],
        data=_loader(),
        num_classes=3,
        test="welch",
        resume=True,
    )
    with pytest.raises(ValueError, match=r"`resume=True` requires `working_dir`"):
        study.run()
    assert trained == []
    assert list(cleandir.iterdir()) == []
    assert study.working_dir is None


# The seeds the flaky method below trained. Module state, not a list it
# closes over: a method's fingerprint covers the values it closes over, as
# they are when the run starts, so a list that grows between the runs would
# make the resume take it for another method and train every cell again.
_FLAKY_CALLS: list = []


def test_a_study_whose_sweep_fails_still_names_its_directory(cleandir):
    """An incomplete training sweep raises; ``study.working_dir`` names the
    directory it ran in, which a Study given it and ``resume=True`` resumes."""
    import pytest

    from mushin.benchmark import IncompleteSweepError

    _FLAKY_CALLS.clear()
    calls = _FLAKY_CALLS

    def flaky(seed):
        _FLAKY_CALLS.append(seed)
        if seed == 9 and _FLAKY_CALLS.count(9) == 1:
            raise RuntimeError("boom")
        return _saving_train(cleandir, "m1")(seed)

    def make(**kwargs):
        return Study(
            methods={"m1": flaky, "m2": _saving_train(cleandir, "m2")},
            load_fn=lambda p: torch.load(p, weights_only=False),
            seeds=[5, 9],
            data=_loader(),
            num_classes=3,
            test="welch",
            on_error="nan",
            **kwargs,
        )

    study = make()
    with pytest.raises(IncompleteSweepError) as raised:
        study.run()
    assert study.working_dir is not None
    assert f"working_dir={study.working_dir!r}" in str(raised.value)
    resumed = make(working_dir=study.working_dir, resume=True)
    result = resumed.run()
    assert resumed.working_dir == study.working_dir
    assert calls == [5, 9, 9]  # only the failed cell trained again
    assert result.data.sizes == {"method": 2, "seed": 2}
