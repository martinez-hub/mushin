import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from mushin.benchmark import BenchmarkResult, compare


def _loader(seed, n=64, d=4, num_classes=3):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(n, d, generator=g)
    y = torch.randint(0, num_classes, (n,), generator=g)
    return DataLoader(TensorDataset(x, y), batch_size=16)


class _Perfect(torch.nn.Module):
    """Cheats: reads the target off a fixed mapping -> always correct."""

    def __init__(self, loader, num_classes=3):
        super().__init__()
        self.num_classes = num_classes
        self._map = {
            tuple(x.tolist()): int(y) for xb, yb in loader for x, y in zip(xb, yb)
        }

    def forward(self, x):
        idx = torch.tensor([self._map[tuple(row.tolist())] for row in x])
        return torch.nn.functional.one_hot(idx, self.num_classes).float() * 10.0


class _AlmostPerfect(_Perfect):
    """Like `_Perfect` but deterministically mislabels its first ``n_wrong`` inputs,
    giving a high-but-non-constant per-model accuracy. A list of these with varying
    ``n_wrong`` has real across-seed variance, so significance is legitimately
    testable (a constant-across-seeds method has no sampling distribution and is
    masked)."""

    def __init__(self, loader, n_wrong, num_classes=3):
        super().__init__(loader, num_classes)
        self.n_wrong = n_wrong
        self._seen = 0

    def forward(self, x):
        out = []
        for row in x:
            y = self._map[tuple(row.tolist())]
            if self._seen < self.n_wrong:
                y = (y + 1) % self.num_classes  # deterministic error
            self._seen += 1
            out.append(y)
        idx = torch.tensor(out)
        return torch.nn.functional.one_hot(idx, self.num_classes).float() * 10.0


def test_compare_end_to_end():
    data = _loader(seed=0)
    good = [_Perfect(data) for _ in range(3)]
    bad = [torch.nn.Linear(4, 3) for _ in range(3)]

    result = compare(
        methods={"good": good, "bad": bad},
        data=data,
        task="classification",
        num_classes=3,
        test="welch",
    )

    assert isinstance(result, BenchmarkResult)
    assert set(result.data.dims) == {"method", "seed"}
    assert result.data.sizes == {"method": 2, "seed": 3}
    assert "accuracy" in result.data.data_vars
    assert float(result.data["accuracy"].sel({"method": "good"}).mean()) == 1.0
    assert len(result.summary()) == 2 * len(result.data.data_vars)


def test_compare_default_test_with_tied_methods():
    # two perfect methods => identical metrics => default wilcoxon must not crash
    data = _loader(seed=0)
    a = [_Perfect(data) for _ in range(3)]
    b = [_Perfect(data) for _ in range(3)]
    result = compare(methods={"a": a, "b": b}, data=data, num_classes=3)
    assert isinstance(result, BenchmarkResult)
    # all comparisons are between identical methods -> none significant
    assert not result.comparisons["significant"].any()


def test_compare_segmentation_end_to_end():
    import torch
    from torch.utils.data import DataLoader, TensorDataset

    from mushin.benchmark import BenchmarkResult, compare

    g = torch.Generator().manual_seed(0)
    x = torch.randn(12, 1, 8, 8, generator=g)
    masks = torch.randint(0, 3, (12, 8, 8), generator=g)
    loader = DataLoader(TensorDataset(x, masks), batch_size=4)

    class Perfect(torch.nn.Module):
        def __init__(self, masks):
            super().__init__()
            self._m = {tuple(xi.flatten().tolist()): mi for xi, mi in zip(x, masks)}

        def forward(self, xb):
            out = []
            for xi in xb:
                m = self._m[tuple(xi.flatten().tolist())]
                out.append(
                    torch.nn.functional.one_hot(m, 3).permute(2, 0, 1).float() * 10
                )
            return torch.stack(out)

    class Bad(torch.nn.Module):
        def forward(self, xb):
            return torch.zeros(xb.shape[0], 3, 8, 8)

    result = compare(
        methods={
            "good": [Perfect(masks) for _ in range(3)],
            "bad": [Bad() for _ in range(3)],
        },
        data=loader,
        task="segmentation",
        num_classes=3,
        test="welch",
    )
    assert isinstance(result, BenchmarkResult)
    assert set(result.data.dims) == {"method", "seed"}
    assert "miou" in result.data.data_vars
    assert float(result.data["miou"].sel({"method": "good"}).mean()) == 1.0


def test_compare_rejects_unknown_task():
    import pytest

    from mushin.benchmark import compare

    with pytest.raises(ValueError, match="not a registered task"):
        compare(methods={"a": []}, data=[], task="bogus_task", num_classes=2)


def test_compare_task_object_requires_num_classes():
    from mushin.benchmark import Task, compare

    # requires_num_classes defaults to True; passing a Task object (not a string)
    # without num_classes must still hit the validation branch.
    task = Task(
        battery=lambda num_classes, ignore_index=None: {},
        predict_fn=lambda model, x: (x, x),
    )
    with pytest.raises(ValueError, match="num_classes"):
        compare(methods={"a": []}, data=[], task=task)


@pytest.mark.parametrize("task", ["classification", "segmentation"])
def test_the_num_classes_error_names_the_task_that_needs_it(task):
    from mushin.benchmark import compare

    # Only the batteries sized by class count need num_classes; the message
    # used to say it was required whenever `metrics` was not provided, which
    # the regression, detection and other batteries contradict.
    with pytest.raises(ValueError, match=f"required for task='{task}' when"):
        compare(methods={"a": []}, data=[], task=task)


def test_compare_detection_does_not_demand_num_classes(monkeypatch):
    import torch
    from torchmetrics import Metric

    from mushin.benchmark import _tasks, compare

    class Const(Metric):
        def __init__(self):
            super().__init__()
            self.add_state("v", default=torch.tensor(0.0), dist_reduce_fx="sum")

        def update(self, preds, target):
            self.v = torch.tensor(0.5)

        def compute(self):
            return self.v

    def fake_battery(num_classes=None, ignore_index=None):
        return {"score": Const()}

    monkeypatch.setitem(
        _tasks._TASKS,
        "detection",
        _tasks.Task(
            fake_battery,
            lambda m, x: (m(x), None),
            frozenset(),
            requires_num_classes=False,
        ),
    )

    class M(torch.nn.Module):
        def forward(self, x):
            return x

    data = [(torch.tensor([1.0]), torch.tensor([1.0]))]
    result = compare({"a": [M(), M()], "b": [M(), M()]}, data, task="detection")
    assert "score" in result.data.data_vars


def test_compare_rejects_one_shot_iterator():
    import pytest
    import torch

    from mushin.benchmark import compare

    one_shot = iter([(torch.randn(4, 4), torch.randint(0, 3, (4,)))])
    with pytest.raises(TypeError, match="re-iterable"):
        compare(
            methods={"a": [torch.nn.Linear(4, 3)]},
            data=one_shot,
            task="classification",
            num_classes=3,
        )


def test_compare_single_seed_warns_underpowered_and_no_significance():
    # n=1: the underpowered warning (from the default wilcoxon) must propagate
    # through the public compare() API, and nothing may be flagged significant.
    # (The stats engine's n=1 NaN handling is covered separately in test_stats.)
    data = _loader(seed=0)
    with pytest.warns(UserWarning, match="cannot reach alpha"):
        result = compare(
            methods={"a": [_Perfect(data)], "b": [torch.nn.Linear(4, 3)]},
            data=data,
            task="classification",
            num_classes=3,
        )  # default test == wilcoxon
    assert result.data.sizes["seed"] == 1
    assert "accuracy" in result.data.data_vars
    assert not result.comparisons["significant"].any()


def test_compare_flags_significant_difference_end_to_end():
    # positive significance through the public compare(): clearly-better models
    # across several seeds -> the accuracy comparison is flagged significant with
    # the correct sign. (Only ever asserted on synthetic dicts at the
    # compare_methods level before.)
    data = _loader(seed=0)
    torch.manual_seed(0)  # make the bad models' random init deterministic
    result = compare(
        methods={
            # high but non-constant accuracy across seeds, so significance is a real
            # test (a zero-variance method would be masked, not significant).
            "good": [_AlmostPerfect(data, n_wrong=k) for k in (0, 1, 2, 1, 2, 3)],
            "bad": [torch.nn.Linear(4, 3) for _ in range(6)],
        },
        data=data,
        task="classification",
        num_classes=3,
        test="welch",  # wilcoxon is underpowered at small n; welch can reach alpha
    )
    row = result.comparisons[result.comparisons["metric"] == "accuracy"].iloc[0]
    assert row["significant"]
    # mean_diff is method_a - method_b; identify the better method sign-robustly.
    better = row["method_a"] if row["mean_diff"] > 0 else row["method_b"]
    assert better == "good"


def test_compare_accepts_task_object():
    from torchmetrics.classification import MulticlassAccuracy

    from mushin.benchmark import compare
    from mushin.benchmark._tasks import Task

    data = _loader(seed=0)
    good = [_Perfect(data) for _ in range(3)]
    bad = [torch.nn.Linear(4, 3) for _ in range(3)]

    task = Task(
        battery=lambda num_classes, ignore_index=None: {
            "accuracy": MulticlassAccuracy(num_classes=num_classes, average="micro")
        },
        predict_fn=lambda model, x: (model(x).argmax(dim=-1), model(x).softmax(dim=-1)),
        description="acc-only classification",
    )
    result = compare(
        methods={"good": good, "bad": bad},
        data=data,
        task=task,
        num_classes=3,
    )
    assert isinstance(result, BenchmarkResult)
    assert "accuracy" in result.data


def test_compare_accepts_registered_task_name():
    from torchmetrics.classification import MulticlassAccuracy

    from mushin.benchmark import compare
    from mushin.benchmark._tasks import Task, register_task

    register_task(
        "acc_only",
        Task(
            battery=lambda num_classes, ignore_index=None: {
                "accuracy": MulticlassAccuracy(num_classes=num_classes, average="micro")
            },
            predict_fn=lambda model, x: (
                model(x).argmax(dim=-1),
                model(x).softmax(dim=-1),
            ),
        ),
        overwrite=True,
    )
    data = _loader(seed=1)
    models = [_Perfect(data) for _ in range(3)]
    result = compare(methods={"m": models}, data=data, task="acc_only", num_classes=3)
    assert "accuracy" in result.data


class _DTypeSpy(__import__("torchmetrics").Metric):
    """Records what it was fed (dtype/shape) and computes a constant."""

    def __init__(self):
        super().__init__()
        self.add_state("n", default=torch.tensor(0), dist_reduce_fx="sum")
        self.seen = []

    def update(self, preds, target):
        self.seen.append((preds.dtype, tuple(preds.shape)))
        self.n += 1

    def compute(self):
        return torch.tensor(0.5)


def test_custom_metrics_do_not_inherit_task_prob_routing():
    # With metrics= given and prob_metrics=None, NO metric may silently receive
    # the task's default prob routing -- even one named like a task prob metric.
    data = _loader(seed=0)
    spy = _DTypeSpy()
    compare(
        methods={"m": [_Perfect(data)]},
        data=data,
        task="classification",
        metrics={"auroc": spy},
    )
    assert all(dtype == torch.int64 for dtype, _ in spy.seen)  # hard preds


def test_explicit_prob_metrics_routes_probabilities():
    data = _loader(seed=0)
    spy = _DTypeSpy()
    compare(
        methods={"m": [_Perfect(data)]},
        data=data,
        task="classification",
        metrics={"brier": spy},
        prob_metrics={"brier"},
    )
    # probabilities: float, (batch, num_classes)
    assert all(dtype.is_floating_point and shape[-1] == 3 for dtype, shape in spy.seen)


def test_prob_metrics_outside_battery_raises():
    data = _loader(seed=0)
    with pytest.raises(ValueError, match="prob_metrics"):
        compare(
            methods={"m": [_Perfect(data)]},
            data=data,
            task="classification",
            metrics={"acc": _DTypeSpy()},
            prob_metrics={"brier"},
        )


class _Spy(torch.nn.Module):
    """Counts its forward calls: a refusal up front must leave it at zero."""

    calls = 0

    def forward(self, x):
        type(self).calls += 1
        return torch.zeros(len(x), 3)


@pytest.mark.parametrize(
    ("names", "message"),
    [(["a", "a\x00"], r"'a' and 'a\\x00' become 'a'"), ([1, "1"], "1 and '1'")],
)
def test_method_names_that_share_a_label_are_refused_before_any_model_runs(
    names, message
):
    _Spy.calls = 0
    with pytest.raises(ValueError, match=message):
        compare({n: [_Spy(), _Spy()] for n in names}, _loader(0), num_classes=3)
    assert _Spy.calls == 0


def test_metric_names_that_read_alike_are_refused_before_any_model_runs():
    from torchmetrics.classification import MulticlassAccuracy

    _Spy.calls = 0
    battery = {1: MulticlassAccuracy(3), "1": MulticlassAccuracy(3)}
    with pytest.raises(ValueError, match="1 and '1' read '1'"):
        compare({"a": [_Spy(), _Spy()]}, _loader(0), metrics=battery)
    assert _Spy.calls == 0


@pytest.mark.parametrize("alpha", [0, 1, 95, float("nan")])
def test_an_alpha_outside_zero_to_one_is_refused_before_any_model_runs(alpha):
    """alpha was never checked: compare evaluated every model on every seed,
    then flagged every pair significant (alpha above 1) or none (NaN)."""
    _Spy.calls = 0
    with pytest.raises(ValueError, match="alpha must be a significance level"):
        compare({"a": [_Spy(), _Spy()]}, _loader(0), num_classes=3, alpha=alpha)
    assert _Spy.calls == 0


def test_a_dict_metric_key_reading_as_another_metric_name_collides():
    from mushin.benchmark._inference import accumulate_metric

    out = {"1": 0.5}
    with pytest.raises(ValueError, match="colliding"):
        accumulate_metric(out, "per_class", {1: torch.tensor(0.25)})
    with pytest.raises(ValueError, match="1 and '1' read '1'"):
        accumulate_metric({}, "per_class", {1: 0.25, "1": 0.75})


@pytest.mark.parametrize(
    ("counts", "message"),
    [
        ((2, 1), "ragged `methods`: method 'b' has 1 model"),
        ((2, 0), "'b' has no models"),
    ],
)
def test_a_ragged_or_empty_set_of_models_is_refused_before_any_model_runs(
    counts, message
):
    _Spy.calls = 0
    methods = {name: [_Spy() for _ in range(k)] for name, k in zip("ab", counts)}
    with pytest.raises(ValueError, match=message):
        compare(methods, _loader(0), num_classes=3)
    assert _Spy.calls == 0


def test_a_method_given_as_a_one_shot_iterable_is_still_evaluated():
    """No len() to check up front: it is counted as it is evaluated."""
    import warnings

    loader = _loader(0)
    models = {"a": [_Perfect(loader), _Perfect(loader)]}
    models["b"] = (m for m in [_Perfect(loader), _Perfect(loader)])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # both methods are constant across seeds
        result = compare(models, loader, num_classes=3, test="welch")
    assert result.data.sizes == {"method": 2, "seed": 2}


class _Noisy(torch.utils.data.Dataset):
    """An evaluation set whose items get a random transform (noise added on
    each read), as a training augmentation left on at evaluation does."""

    def __init__(self, x, y):
        self.x, self.y = x, y

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        return self.x[i] + 0.5 * torch.randn_like(self.x[i]), self.y[i]


def _passes_differ(kind):
    """A loader whose passes give other items, by ``kind``."""
    g = torch.Generator().manual_seed(0)
    x = torch.randn(60, 4, generator=g)
    y = torch.randint(0, 3, (60,), generator=g)
    if kind == "shuffle":
        return DataLoader(TensorDataset(x, y), batch_size=16, shuffle=True)
    if kind == "shuffle-drop-last":
        return DataLoader(
            TensorDataset(x, y), batch_size=16, shuffle=True, drop_last=True
        )
    assert kind == "random-transform"
    return DataLoader(_Noisy(x, y), batch_size=16)


@pytest.mark.parametrize("kind", ["shuffle", "shuffle-drop-last", "random-transform"])
def test_compare_refuses_data_whose_passes_give_other_items(kind):
    """The same model given as two methods must score the same: they are
    one model on one test set. A loader whose passes differ is refused,
    naming the cause and the fix, at the second model's first differing
    batch: a shuffled loader that drops its last batch, or a random
    transform at evaluation, scores each model on items of its own, and a
    shuffle alone batches the items apart on each pass, which a metric
    accumulated over the whole set does not see but one averaged per batch
    does, and `compare` cannot tell which a battery holds.

    Regression: found in an audit of the evaluation layer (U1): `compare`
    took each pass as it came, and under `shuffle-drop-last` and
    `random-transform` two copies of one model scored apart (accuracy
    0.458 and 0.333 for one, 0.417 and 0.417 for the other), so a paired
    test could find a difference between a model and itself."""
    torch.manual_seed(0)
    model = torch.nn.Linear(4, 3)
    data = _passes_differ(kind)
    with pytest.raises(ValueError, match=r"shuffle=False") as refused:
        compare(
            {"a": [model, model], "b": [model, model]},
            data,
            num_classes=3,
            test="ttest_rel",
        )
    message = str(refused.value)
    assert "`data` gave model 1 of method 'a' other batches" in message
    assert "than it gave model 0 of method 'a'" in message


def test_compare_takes_data_whose_passes_give_the_same_items():
    """A loader that gives the same batches on every pass (no shuffle, a
    fixed transform; `drop_last` with no shuffle drops the same items each
    time), a list of batches, and batches of nested dicts and lists, as a
    detection task's targets are, are all taken; the same model given as
    two methods then scores the same."""
    import numpy as np

    g = torch.Generator().manual_seed(0)
    x = torch.randn(60, 4, generator=g)
    y = torch.randint(0, 3, (60,), generator=g)
    model = torch.nn.Linear(4, 3)
    for data in (
        DataLoader(TensorDataset(x, y), batch_size=16),
        DataLoader(TensorDataset(x, y), batch_size=16, drop_last=True),
        [(x[:30], y[:30]), (x[30:], y[30:])],
    ):
        result = compare(
            {"a": [model, model], "b": [model, model]}, data, num_classes=3
        )
        scores = result.data["accuracy"]
        assert np.array_equal(scores.sel({"method": "a"}), scores.sel({"method": "b"}))

    # Targets as a detection task gives them: a list of dicts per batch,
    # here with a value of no type the fingerprint knows (an object: it
    # stands for its type, the same on every pass).
    nested = [
        (x[:2], [{"boxes": torch.zeros(1, 4), "id": 7, "note": object()}]),
        (x[2:4], [{"boxes": torch.ones(2, 4), "id": 8, "note": object()}]),
    ]
    spy = _DTypeSpy()
    compare(
        {"a": [model, model]},
        nested,
        predict_fn=lambda m, x: (m(x), None),
        metrics={"spy": spy},
    )
    assert len(spy.seen) == 4  # two batches for each model


def _huge_sparse(value):
    """A sparse batch of a trillion columns, whose dense form (8 TB) cannot
    be allocated, with two entries, the second ``value``."""
    return torch.sparse_coo_tensor(
        torch.tensor([[0, 1], [5, 10**11]]),
        torch.tensor([1.0, value]),
        (2, 10**12),
        check_invariants=True,
    )


def test_compare_checks_sparse_batches_by_their_entries():
    """A sparse batch (a bag of words over a large vocabulary) reaches the
    model as it is, and the check that every pass gives the same batches
    reads its indices and values, never its dense form, so a batch whose
    dense form would not fit in memory is checked as cheaply as its
    entries. Two copies of one model score the same on sparse_coo and
    sparse_csr batches, and a pass whose sparse batch differs is refused.

    Regression: a review of the check found that it densified each sparse
    batch (a float32 batch of 128 rows by a million columns took 512 MB to
    fingerprint), which could run out of memory where `compare` had run."""
    import numpy as np

    from mushin.benchmark.compare import _SamePasses

    g = torch.Generator().manual_seed(0)
    x = torch.randn(48, 4, generator=g)
    x[x < 0.5] = 0
    y = torch.randint(0, 3, (48,), generator=g)
    model = torch.nn.Linear(4, 3)
    for sparse in (torch.Tensor.to_sparse, torch.Tensor.to_sparse_csr):
        data = [(sparse(x[i : i + 16]), y[i : i + 16]) for i in range(0, 48, 16)]
        result = compare(
            {"a": [model, model], "b": [model, model]}, data, num_classes=3
        )
        scores = result.data["accuracy"]
        assert np.array_equal(scores.sel({"method": "a"}), scores.sel({"method": "b"}))

    passes = _SamePasses([_huge_sparse(2.0)])
    assert len(list(passes.of("model 0"))) == 1
    assert len(list(passes.of("model 1"))) == 1  # the same batch: taken
    passes.data = [_huge_sparse(3.0)]
    with pytest.raises(ValueError, match=r"its batch 0 differs"):
        list(passes.of("model 2"))


@pytest.mark.parametrize("layout", [torch.strided, torch.jagged])
def test_compare_checks_nested_tensor_batches_by_their_parts(layout):
    """A batch of sequences of other lengths given as a nested tensor has
    no one shape or byte view; the check reads each of its sequences, so a
    pass that gives the same batch is taken and one whose batch differs in
    any sequence is refused.

    Regression: the check read every tensor's shape, which a nested
    tensor of the strided layout does not have, and densified any other
    layout, which a jagged one does not support, so a nested batch raised
    where `compare` had taken it."""
    import warnings

    from mushin.benchmark.compare import _SamePasses

    def batch(last):
        with warnings.catch_warnings():
            # torch warns that its strided nested tensors are a prototype.
            warnings.simplefilter("ignore", UserWarning)
            return torch.nested.nested_tensor(
                [torch.ones(2), torch.full((3,), last)], layout=layout
            )

    passes = _SamePasses([batch(0.0)])
    assert len(list(passes.of("model 0"))) == 1
    passes.data = [batch(0.0)]
    assert len(list(passes.of("model 1"))) == 1  # the same batch: taken
    passes.data = [batch(1.0)]
    with pytest.raises(ValueError, match=r"its batch 0 differs"):
        list(passes.of("model 2"))


def test_compare_tells_apart_batches_whose_values_run_together():
    """The check frames every value it reads with its kind and length, so
    batches whose values would run together read apart: ``[1, 23]`` against
    ``[12, 3]``, and a NumPy scalar by its value. A pass that gives the same
    batch is taken; one that gives the other is refused.

    Regression: a review of the check found that it wrote each plain value's
    ``repr`` with nothing between them, so a pass of ``([12, 3], [0, 0])``
    after one of ``([1, 23], [0, 0])`` was taken for the same batch (both
    read ``123``), and that a NumPy scalar other than np.float64 stood for
    its type alone, so a pass that gave any other value of it was taken."""
    import numpy as np

    from mushin.benchmark.compare import _SamePasses

    for first, later in (
        (([1, 23], [0, 0]), ([12, 3], [0, 0])),
        ((["ab", "c"],), (["a", "bc"],)),
        (({"a": 1, "b": 23},), ({"a": 1, "b": 2, "": 3},)),
        ((np.int64(1),), (np.int64(2),)),
        ((np.bool_(True),), (np.bool_(False),)),
        (
            (torch.tensor([1]), torch.tensor([2, 3])),
            (torch.tensor([1, 2]), torch.tensor([3])),
        ),
    ):
        passes = _SamePasses([first])
        assert len(list(passes.of("model 0"))) == 1
        assert len(list(passes.of("model 1"))) == 1  # the same batch: taken
        passes.data = [later]
        with pytest.raises(ValueError, match=r"its batch 0 differs"):
            list(passes.of("model 2"))


def _views_of(values):
    """``values`` (2,000 complex numbers) as three batches that read them
    through what torch keeps apart from their bytes: a conjugate view, the
    negative view of the first one's imaginary part (one element, so
    contiguous with its bit left set and its stride of 2), and the real
    part of every other one sliced to one element."""
    plain = torch.tensor(values)
    return (plain.conj(), plain[:1].conj().imag, plain.real[::2][:1])


def _quantized(values, scale):
    import warnings

    with warnings.catch_warnings():
        # torch 2.15 deprecates its quantized dtypes, which it still makes.
        warnings.simplefilter("ignore", UserWarning)
        return torch.quantize_per_tensor(values, scale, 0, torch.qint32)


def test_compare_reads_a_view_by_its_values_not_its_repr():
    """A conjugate view, a negative one, one element sliced over a stride
    and a quantized tensor are read by their values, as any other tensor
    is: a pass whose batch differs from the first's in one element is
    refused, wherever that element is and however little it differs, and
    one whose quantized batch holds the same integers at another scale
    (other values) is refused too.

    Regression: found by Codex's review of #569, and the rest with it.
    torch gives none of the first three a byte view, and the check fell
    back to their ``repr``, which rounds to four digits and elides all but
    the edges of a tensor of more than 1,000 elements: a pass that changed
    an element in the middle, or past the fourth digit, was taken for the
    same batch. A quantized tensor was read by its integers alone."""
    from mushin.benchmark.compare import _SamePasses

    first = [complex(1.5 + i / 1e5, 1.5 + i / 1e5) for i in range(2000)]
    later = list(first)
    later[0] += complex(1e-5, 1e-5)  # past the fourth digit
    later[1000] += 1.0  # in the middle
    cases = list(zip(_views_of(first), _views_of(later)))
    whole = torch.arange(2000.0)
    cases.append((_quantized(whole, 1.0), _quantized(2 * whole, 2.0)))
    for before, after in cases:
        passes = _SamePasses([before])
        assert len(list(passes.of("model 0"))) == 1
        passes.data = [before.clone()]
        assert len(list(passes.of("model 1"))) == 1  # the same batch: taken
        passes.data = [after]
        with pytest.raises(ValueError, match=r"its batch 0 differs"):
            list(passes.of("model 2"))


def test_compare_reads_a_structured_array_by_its_fields():
    """An aligned structured array holds padding between its fields, which
    no value sets: the check reads its fields, so a pass whose batch has the
    same fields over other padding is taken, and one whose field differs is
    refused.

    Regression: found with the review above. The check read every array's
    bytes, padding included, so two passes over one dataset that built its
    records with ``np.empty`` could be refused as giving other batches."""
    import numpy as np

    from mushin.benchmark.compare import _SamePasses

    record = np.dtype([("label", "i1"), ("score", "f8")], align=True)
    first = np.zeros(3, record)
    first["score"] = [0.5, 0.25, 0.125]
    padded = first.copy()
    padded.view(np.uint8)[1:8] = 7  # the padding after the first label
    assert (padded == first).all()
    changed = first.copy()
    changed["label"][2] = 1
    passes = _SamePasses([first])
    assert len(list(passes.of("model 0"))) == 1
    passes.data = [padded]
    assert len(list(passes.of("model 1"))) == 1  # the same records: taken
    passes.data = [changed]
    with pytest.raises(ValueError, match=r"its batch 0 differs"):
        list(passes.of("model 2"))
