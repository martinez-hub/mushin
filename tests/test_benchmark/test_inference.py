import math

import numpy as np
import pytest
import torch
from hypothesis import example, given
from hypothesis import strategies as st

from mushin.benchmark._inference import _as_float


def test_evaluate_with_dict_output_model_and_custom_predict_fn():
    # Real models (e.g. torchvision segmentation) return a dict {"out": logits},
    # not a tensor, so the default predict_fn can't be used. A custom predict_fn
    # extracting ["out"] must flow through evaluate end-to-end. This locks in the
    # segmentation-dogfood friction.
    import torch
    from torch.utils.data import DataLoader, TensorDataset

    from mushin.benchmark._inference import evaluate
    from mushin.benchmark._metrics import classification_battery

    g = torch.Generator().manual_seed(0)
    x = torch.randn(20, 4, generator=g)
    y = torch.randint(0, 3, (20,), generator=g)
    loader = DataLoader(TensorDataset(x, y), batch_size=8)
    mapping = {tuple(xi.tolist()): int(yi) for xi, yi in zip(x, y)}

    class DictModel(torch.nn.Module):
        def forward(self, xb):
            idx = torch.tensor([mapping[tuple(r.tolist())] for r in xb])
            logits = torch.nn.functional.one_hot(idx, 3).float() * 10.0
            return {"out": logits}  # dict output, like torchvision seg models

    def predict(model, xb):
        logits = model(xb)["out"]
        probs = torch.softmax(logits, dim=-1)
        return probs.argmax(dim=-1), probs

    out = evaluate(
        DictModel(),
        loader,
        classification_battery(3),
        predict,
        prob_metrics=frozenset({"auroc", "ece"}),
    )
    assert out["accuracy"] == 1.0


def test_evaluate_segmentation_ignores_void_across_batches():
    # ignore_index must exclude void pixels through the *streaming* evaluate path
    # (the existing test only covers a one-shot computation). Model is
    # correct on every non-void pixel; its arbitrary void prediction must not
    # count because the void label is excluded.
    import torch
    from torch.utils.data import DataLoader, TensorDataset

    from mushin.benchmark._inference import evaluate
    from mushin.benchmark._metrics import segmentation_battery
    from mushin.benchmark._predict import default_segmentation_predict_fn

    g = torch.Generator().manual_seed(0)
    N, C, H, W = 8, 3, 6, 6
    x = torch.randn(N, 1, H, W, generator=g)
    true = torch.randint(0, C, (N, H, W), generator=g)  # the real classes
    target = true.clone()
    target[:, 0, 0] = 255  # one void pixel per image
    loader = DataLoader(TensorDataset(x, target), batch_size=4)  # 2 batches
    mapping = {tuple(xi.flatten().tolist()): t for xi, t in zip(x, true)}

    class PerfectSeg(torch.nn.Module):
        def forward(self, xb):
            outs = []
            for xi in xb:
                t = mapping[tuple(xi.flatten().tolist())]  # predict the true class
                outs.append(
                    torch.nn.functional.one_hot(t, C).permute(2, 0, 1).float() * 10
                )
            return torch.stack(outs)

    res = evaluate(
        PerfectSeg(),
        loader,
        segmentation_battery(C, ignore_index=255),
        default_segmentation_predict_fn,
        prob_metrics=frozenset(),
    )
    assert res["pixel_acc"] == 1.0
    assert res["miou"] == 1.0


def test_evaluate_streams_and_matches_one_shot():
    import torch
    from torch.utils.data import DataLoader, TensorDataset

    from mushin.benchmark._inference import accumulate_metric, evaluate
    from mushin.benchmark._metrics import classification_battery
    from mushin.benchmark._predict import default_classification_predict_fn

    g = torch.Generator().manual_seed(0)
    x = torch.randn(20, 4, generator=g)
    y = torch.randint(0, 3, (20,), generator=g)
    loader = DataLoader(TensorDataset(x, y), batch_size=8)
    model = torch.nn.Linear(4, 3)

    battery = classification_battery(3)
    streamed = evaluate(
        model,
        loader,
        battery,
        default_classification_predict_fn,
        prob_metrics=frozenset({"auroc", "ece"}),
    )
    with torch.no_grad():
        preds, probs = default_classification_predict_fn(model, x)
    # Each metric called once on the whole set, probabilities for the two that
    # take them.
    one_shot: dict[str, float] = {}
    for name, metric in classification_battery(3).items():
        inp = probs if name in {"auroc", "ece"} else preds
        accumulate_metric(one_shot, name, metric(inp, y))
    assert streamed.keys() == one_shot.keys()
    for k in streamed:
        assert abs(streamed[k] - one_shot[k]) < 1e-5


def test_evaluate_explicit_device_and_resets_between_calls():
    # evaluate(device=...) must run on the given device, and reusing the same
    # battery dict across calls must NOT leak metric state (evaluate resets each
    # metric before the batch loop).
    import torch
    from torch.utils.data import DataLoader, TensorDataset

    from mushin.benchmark._inference import evaluate
    from mushin.benchmark._metrics import classification_battery
    from mushin.benchmark._predict import default_classification_predict_fn

    def loader(seed):
        g = torch.Generator().manual_seed(seed)
        x = torch.randn(16, 4, generator=g)
        y = torch.randint(0, 3, (16,), generator=g)
        return DataLoader(TensorDataset(x, y), batch_size=8)

    model = torch.nn.Linear(4, 3)
    cpu = torch.device("cpu")
    pm = frozenset({"auroc", "ece"})

    battery = classification_battery(3)
    evaluate(
        model,
        loader(1),
        battery,
        default_classification_predict_fn,
        prob_metrics=pm,
        device=cpu,
    )  # first call dirties the metric state
    reused = evaluate(
        model,
        loader(2),
        battery,
        default_classification_predict_fn,
        prob_metrics=pm,
        device=cpu,
    )  # same battery, different data
    fresh = evaluate(
        model,
        loader(2),
        classification_battery(3),
        default_classification_predict_fn,
        prob_metrics=pm,
        device=cpu,
    )

    assert reused.keys() == fresh.keys()
    for k in reused:
        assert abs(reused[k] - fresh[k]) < 1e-6  # no carryover from the first call


def test_to_device_moves_tensors_in_nested_structures():
    import torch

    from mushin.benchmark._inference import _to_device

    dev = torch.device("cpu")
    obj = [
        {"boxes": torch.zeros(2, 4), "labels": torch.tensor([1, 2])},
        torch.ones(3),
    ]
    moved = _to_device(obj, dev)
    assert isinstance(moved, list)
    assert moved[0]["boxes"].device == dev and moved[0]["labels"].device == dev
    assert moved[1].device == dev
    # non-tensors pass through unchanged
    assert _to_device("a string", dev) == "a string"
    assert _to_device(7, dev) == 7


def test_to_device_handles_namedtuple():
    import collections

    import torch

    from mushin.benchmark._inference import _to_device

    Point = collections.namedtuple("Point", ["a", "b"])
    p = Point(torch.zeros(2), torch.ones(3))
    moved = _to_device(p, torch.device("cpu"))
    assert isinstance(moved, Point)  # type preserved, not collapsed to a plain tuple
    assert moved.a.device == torch.device("cpu")
    assert torch.equal(moved.b, torch.ones(3))


def test_expand_metric_value_scalar_dict_and_passthrough():
    import torch

    from mushin.benchmark._inference import expand_metric_value

    # scalar -> kept under the battery name
    assert expand_metric_value("acc", torch.tensor(0.5)) == {"acc": 0.5}
    # dict -> one entry per key (the metric's own key names)
    out = expand_metric_value(
        "map", {"map": torch.tensor(0.25), "map_50": torch.tensor(0.75)}
    )
    assert out == {"map": 0.25, "map_50": 0.75}
    # `expand_metric_value` does NOT special-case -1.0 — the COCO sentinel is
    # normalized to NaN upstream (inside the detection mAP battery), so a -1 from
    # any other metric (e.g. an IoU variant) passes through verbatim here.
    assert expand_metric_value("giou", {"giou": torch.tensor(-1.0)}) == {"giou": -1.0}


def test_evaluate_rejects_colliding_metric_names():
    """Two battery metrics producing the same data-variable name must raise, not
    silently overwrite (a scalar `score` vs another metric returning {"score": ...})."""
    import pytest
    import torch
    from torchmetrics import Metric

    from mushin.benchmark._inference import evaluate

    class Scalar(Metric):
        def __init__(self):
            super().__init__()
            self.add_state("v", default=torch.tensor(0.0), dist_reduce_fx="sum")

        def update(self, preds, target):
            self.v = torch.tensor(1.0)

        def compute(self):
            return self.v

    class DictScore(Metric):
        def __init__(self):
            super().__init__()
            self.add_state("v", default=torch.tensor(0.0), dist_reduce_fx="sum")

        def update(self, preds, target):
            self.v = torch.tensor(2.0)

        def compute(self):
            return {"score": self.v}

    data = [(torch.tensor([1.0]), torch.tensor([0]))]
    with pytest.raises(ValueError, match="colliding"):
        evaluate(
            torch.nn.Identity(),
            data,
            {"score": Scalar(), "other": DictScore()},
            predict_fn=lambda m, x: (m(x), None),
            prob_metrics=frozenset(),
        )


def test_expand_metric_value_rejects_non_scalar():
    import pytest
    import torch

    from mushin.benchmark._inference import expand_metric_value

    with pytest.raises(TypeError, match="non-scalar"):
        expand_metric_value("classes", {"classes": torch.tensor([0, 1, 2])})


def test_evaluate_expands_dict_metric_and_keeps_scalar():
    import torch
    from torchmetrics import Metric

    from mushin.benchmark._inference import evaluate

    class ScalarMetric(Metric):
        def __init__(self):
            super().__init__()
            self.add_state("v", default=torch.tensor(0.0), dist_reduce_fx="sum")

        def update(self, preds, target):
            self.v = preds.float().mean()

        def compute(self):
            return self.v

    class DictMetric(Metric):
        def __init__(self):
            super().__init__()
            self.add_state("v", default=torch.tensor(0.0), dist_reduce_fx="sum")

        def update(self, preds, target):
            self.v = preds.float().mean()

        def compute(self):
            return {"a": self.v, "b": self.v + 1}

    model = torch.nn.Identity()
    data = [(torch.tensor([1.0, 1.0]), torch.tensor([0, 0]))]  # one re-iterable batch

    out = evaluate(
        model,
        data,
        {"s": ScalarMetric(), "d": DictMetric()},
        predict_fn=lambda m, x: (m(x), None),
        prob_metrics=frozenset(),
    )
    assert out == {"s": 1.0, "a": 1.0, "b": 2.0}


def test_evaluate_uses_custom_update_fn():
    import torch
    from torchmetrics import MeanMetric

    from mushin.benchmark._inference import evaluate

    # data yields (x, y) where y is a (value, weight) tuple — a shape the default
    # (preds, target) loop could not handle; the custom update_fn unpacks it.
    data = [(torch.zeros(2, 1), (torch.tensor([1.0, 3.0]), torch.tensor([1.0, 1.0])))]
    model = torch.nn.Identity()
    battery = {"m": MeanMetric()}

    def predict_fn(model, x):
        return torch.tensor([1.0, 3.0]), None

    calls = {"n": 0}

    def update_fn(battery, preds, probs, target):
        calls["n"] += 1
        value, _weight = target
        battery["m"].update(value)

    out = evaluate(model, data, battery, predict_fn, frozenset(), update_fn=update_fn)
    assert calls["n"] == 1
    assert out["m"] == 2.0  # mean of [1.0, 3.0]


def test_evaluate_default_update_fn_unchanged():
    import torch
    from torchmetrics.classification import MulticlassAccuracy

    from mushin.benchmark._inference import evaluate

    data = [(torch.zeros(3, 2), torch.tensor([0, 1, 2]))]
    model = torch.nn.Identity()
    battery = {"acc": MulticlassAccuracy(num_classes=3, average="micro")}

    def predict_fn(model, x):
        return torch.tensor([0, 1, 2]), None  # all correct

    out = evaluate(model, data, battery, predict_fn, frozenset())  # update_fn omitted
    assert out["acc"] == 1.0


# A value holding one number: the number itself, a numpy scalar, or a tensor or
# numpy array of size 1 in any shape (0-d, (1,), (1, 1), ...), wrapped in up to
# three one-element lists or tuples.
_ONES = st.lists(st.just(1), max_size=3).map(tuple)


@st.composite
def _one_number(draw):
    v = draw(st.floats(allow_nan=False))
    kind = draw(st.sampled_from(["float", "np_scalar", "numpy", "torch"]))
    if kind == "float":
        value = v
    elif kind == "np_scalar":
        value = np.float64(v)
    elif kind == "numpy":
        value = np.full(draw(_ONES), v)
    else:
        value = torch.full(draw(_ONES), v, dtype=torch.float64)
    for wrap in draw(st.lists(st.sampled_from([list, tuple]), max_size=3)):
        value = wrap([value])
    return v, value


# -W error: float() of a 1-d numpy array warns (DeprecationWarning, NumPy 1.25
# to 2.4) or fails (NumPy 2.5); the coercion must do neither on any release.
@pytest.mark.filterwarnings("error")
@given(case=_one_number())
@example(case=(0.5, [0.5]))
@example(case=(0.5, (0.5,)))
@example(case=(0.5, np.array([0.5])))
@example(case=(0.5, [[np.array([[0.5]])]]))
@example(case=(0.5, [torch.tensor([0.5])]))
def test_a_metric_value_holding_one_number_is_that_number(case):
    """Every value holding exactly one number coerces to it, whatever wraps it.

    Regression: S02. `_as_float([0.5])` raised float()'s own TypeError (a
    one-element list passed the size guard), and a 1-d numpy array of size 1
    reached float(), deprecated in NumPy 1.25 and an error from NumPy 2.5."""
    expected, value = case
    assert _as_float(value) == expected


@given(
    shape=st.lists(st.integers(0, 3), min_size=1, max_size=3)
    .map(tuple)
    .filter(lambda s: int(np.prod(s)) != 1),
    kind=st.sampled_from(["numpy", "torch", "list"]),
    wraps=st.integers(0, 2),
)
@example(shape=(2,), kind="list", wraps=1)
def test_a_metric_value_holding_another_count_is_refused_with_its_shape(
    shape, kind, wraps
):
    """A value of any other size is refused with the "must return scalar"
    message and its shape, the one-element wrappers around it included."""
    if kind == "numpy":
        value = np.zeros(shape)
    elif kind == "torch":
        value = torch.zeros(shape)
    else:
        value = np.zeros(shape).tolist()
        # A list cannot hold the dims after a 0 (np.zeros((0, 2)).tolist() is []).
        shape = np.shape(value)
    for _ in range(wraps):
        value = [value]
    full = (1,) * wraps + shape
    with pytest.raises(TypeError, match="battery metrics must return scalar") as e:
        _as_float(value)
    assert f"shape {full}" in str(e.value)


@pytest.mark.parametrize(
    "value",
    [
        None,
        "abc",
        1 + 2j,
        np.array(["x"]),
        # Text float() would read is still not a number (R14): it was scored
        # as the number it spells.
        "0.5",
        b"0.5",
        bytearray(b"0.5"),
        memoryview(b"0.5"),
        np.str_("0.5"),
        np.bytes_(b"0.5"),
        ["0.5"],
        np.array(["0.5"]),
        "nan",
    ],
)
def test_a_metric_value_that_is_not_a_number_is_refused_by_name(value):
    with pytest.raises(TypeError, match="which is not a number"):
        _as_float(value)


# Text, half of it text float() would read as a number.
_TEXT = st.one_of(
    st.sampled_from(["0.5", "1", "nan", "-inf", " 2e3 ", "1_0"]), st.text(max_size=4)
)
_NUMPY_REAL = [np.bool_, np.int8, np.uint8, np.int64, np.float16, np.float32]
_TORCH_REAL = [torch.bool, torch.int64, torch.float16, torch.bfloat16, torch.float64]


def _numpy_number(draw):
    kind = draw(st.sampled_from(_NUMPY_REAL + [np.float64]))
    if kind is np.bool_:
        return kind(draw(st.booleans()))
    if np.issubdtype(kind, np.integer):
        info = np.iinfo(kind)
        return kind(draw(st.integers(int(info.min), int(info.max))))
    return kind(draw(st.floats(width=np.finfo(kind).bits)))


def _torch_number(draw):
    dtype = draw(st.sampled_from(_TORCH_REAL))
    if dtype is torch.bool:
        v = draw(st.booleans())
    elif dtype is torch.int64:
        v = draw(st.integers(-(2**53), 2**53))
    else:  # every float16 value is a bfloat16 one's neighbour: no overflow
        v = draw(st.floats(width=16))
    return torch.full(draw(_ONES), v, dtype=dtype)


@st.composite
def _metric_value(draw):
    """``(expected, value)``: a value of a type a metric could return, and the
    float it scores as, or None when it is not a number. The value is then
    wrapped in up to one one-element numpy array and two lists or tuples."""
    kind = draw(
        st.sampled_from(
            ["bool", "int", "float", "fraction", "decimal", "numpy", "torch"]
            + ["text", "np_text", "bytes", "bytearray", "memoryview", "np_bytes"]
            + ["none", "complex", "np_complex", "torch_complex", "date", "dict"]
        )
    )
    if kind == "bool":
        value = draw(st.booleans())
    elif kind == "int":
        value = draw(st.integers(-(2**64), 2**64))
    elif kind == "float":
        value = draw(st.floats())  # NaN and the infinities are numbers too
    elif kind == "fraction":
        value = draw(st.fractions())
    elif kind == "decimal":
        value = draw(st.decimals(allow_nan=False))  # a signalling NaN aside
    elif kind == "numpy":
        value = _numpy_number(draw)
    elif kind == "torch":
        value = _torch_number(draw)
    elif kind == "text":
        value = draw(_TEXT)
    elif kind == "np_text":
        value = np.str_(draw(_TEXT))
    elif kind in ("bytes", "bytearray", "memoryview", "np_bytes"):
        raw = draw(_TEXT).encode()
        wrap = {"bytes": bytes, "bytearray": bytearray, "memoryview": memoryview}
        value = wrap.get(kind, np.bytes_)(raw)
    elif kind == "none":
        value = None
    elif kind == "complex":  # an imaginary part of 0 included
        value = draw(st.complex_numbers(allow_nan=False, allow_infinity=False))
    elif kind == "np_complex":
        value = np.complex128(draw(st.complex_numbers(allow_nan=False)))
    elif kind == "torch_complex":
        value = torch.full(draw(_ONES), draw(st.complex_numbers(max_magnitude=1e3)))
    elif kind == "date":
        # In units finer than a microsecond, .item() gives the count of units
        # as an int rather than a date or a timedelta.
        n = draw(st.integers(0, 10**5))
        unit = draw(st.sampled_from(["D", "s", "us", "ns", "ps"]))
        value = draw(st.sampled_from([np.datetime64(n, unit), np.timedelta64(n, unit)]))
    else:
        value = {"score": 0.5}
    if kind in ("bool", "int", "float", "fraction", "decimal", "numpy"):
        expected = float(value)
    elif kind == "torch":
        expected = float(value.to(torch.float64).reshape(-1)[0])
    else:
        expected = None
    # One element in an array numpy builds itself, or in an object array,
    # which holds any value as it is.
    held = draw(st.sampled_from(["as_is", "array", "object_array"]))
    if held == "array" and kind in (
        "float",
        "text",
        "np_text",
        "bytes",
        "complex",
        "date",
    ):
        value = np.array([value])
    elif held == "object_array":
        boxed = np.empty(draw(_ONES), dtype=object)
        boxed.reshape(-1)[0] = value
        value = boxed
    for wrap in draw(st.lists(st.sampled_from([list, tuple]), max_size=2)):
        value = wrap([value])
    return expected, value


def _in_object_array(value):
    """``value`` as the one element of a 0-d object array, which holds it as
    it is (``np.array(value, dtype=object)`` would convert a numpy scalar)."""
    boxed = np.empty((), dtype=object)
    boxed[()] = value
    return boxed


def _same_float(got, expected):
    return type(got) is float and (
        got == expected or (math.isnan(got) and math.isnan(expected))
    )


@pytest.mark.filterwarnings("error")
@given(case=_metric_value())
@example(case=(None, "0.5"))
@example(case=(None, b"0.5"))
@example(case=(None, ["0.5"]))
@example(case=(None, np.array(["0.5"])))
@example(case=(None, np.str_("0.5")))
@example(case=(None, [bytearray(b"5")]))
@example(case=(None, np.complex128(1 + 0j)))
# A numpy scalar an object array holds as it is: float() of a complex one
# drops its imaginary part, and of a void one parses its bytes.
@example(case=(None, _in_object_array(np.complex128(1 + 2j))))
@example(case=(None, _in_object_array(np.void(b"1"))))
@example(case=(None, None))
@example(case=(1.0, True))
@example(case=(0.5, [torch.tensor([0.5], dtype=torch.bfloat16)]))
# A time whose .item() is its count of units, an int, and an array of them,
# which numpy made an object array of those ints.
@example(case=(None, np.timedelta64(5, "ns")))
@example(case=(None, np.array([np.datetime64(5, "ns")])))
def test_a_metric_value_is_scored_only_when_it_is_a_number(case):
    """One rule for what a metric value holding one value scores, in
    `compare`'s battery and in `compare_llms` (a plain callable's score, and
    a torchmetrics metric's value): a real number (a bool, an int, a float, a
    numpy or torch number, a Fraction, a Decimal) scores as itself, under
    -W error; anything else raises TypeError saying it is not a number.

    Regression: R14. The docs and fragment said a value that is not a number
    raises, but _as_float ended in float(), which reads text: "0.5", b"0.5",
    ["0.5"] and np.array(["0.5"]) scored 0.5. compare_llms's torchmetrics
    path read None as NaN and a bytearray as its byte codes, and failed on a
    bfloat16 tensor. Round 2: a datetime64 or timedelta64 in nanoseconds
    still scored its count of units, as .item() gives it."""
    from mushin.llm._compare import _to_scalar

    expected, value = case
    for coerce in (_as_float, lambda v: _to_scalar(v, "m")):
        if expected is None:
            with pytest.raises(TypeError, match="not a number"):
                coerce(value)
        else:
            assert _same_float(coerce(value), expected)
