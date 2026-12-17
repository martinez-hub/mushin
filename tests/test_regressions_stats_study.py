# Copyright 2023, MASSACHUSETTS INSTITUTE OF TECHNOLOGY
# SPDX-License-Identifier: MIT
"""Property tests for the fixed bugs of ``mushin.Study``.

The training sweep (``run_training_sweep``: method names, checkpoint
relocation, the resume fingerprint of the methods mapping) and ``Study`` itself
(the empty-checkpoints guard, the seed coordinate). The sweeps are real Hydra
multiruns, each in its own temporary ``working_dir``; the training functions
write tiny files instead of training.
"""

from __future__ import annotations

import errno
import functools
import os
import tempfile
import warnings
from collections import OrderedDict
from pathlib import Path

import pytest
import torch
import torchmetrics
from hypothesis import HealthCheck, example, given, settings
from hypothesis import strategies as st
from torch.utils.data import DataLoader, TensorDataset

from mushin import Study
from mushin.benchmark import Task
from mushin.benchmark._stats import available_corrections, available_tests
from mushin.study._load import evaluate_checkpoints
from mushin.study._sweep import _method_identities, run_training_sweep

# Each example launches one or two real sweeps, each in a fresh directory made
# under tmp_path, a function-scoped fixture the examples share on purpose. The
# sweep tests also run in `cleandir`, so a training function's files land in a
# temporary directory even if a job does not change into its own.
_SWEEP_SETTINGS = settings(
    deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture]
)


def _fresh(tmp_path) -> Path:
    return Path(tempfile.mkdtemp(dir=tmp_path))


def _quietly(fn, *args, **kwargs):
    """The sweeps warn on resume (a fingerprint mismatch) and the comparison on
    a seed count it cannot judge: these tests judge results, not warnings."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fn(*args, **kwargs)


# Every checkpoint written, in this process: under Hydra's basic launcher the
# jobs run in it.
_SAVED: list[str] = []


def _save(text: str) -> str:
    """Write a "checkpoint" holding ``text`` to a fresh file in the job's
    directory; return its absolute path, as a training function does."""
    _SAVED.append(text)
    fd, path = tempfile.mkstemp(suffix=".ckpt", dir=".")
    # Bytes, not text mode: reading text back would translate a "\r" in a
    # method name to "\n".
    with os.fdopen(fd, "wb") as f:
        f.write(text.encode("utf-8"))
    return str(Path(path).resolve())


def _read(path: str) -> str:
    return Path(path).read_bytes().decode("utf-8")


# --- Hydra-scalar method names ------------------------------------------------

# Method names Hydra's override grammar would read as another value, split, or
# interpolate, beside arbitrary text.
_METHOD_NAME = st.sampled_from(
    ["1", "true", "null", "a,b", "x=y", "[1,2]", "${x}", "'q'", "1e3", "nan"]
    + [" pad ", "~", "a b", "{k: v}", "-1", "0x10"]
) | st.text(min_size=1, max_size=8)


@pytest.mark.usefixtures("cleandir")
@_SWEEP_SETTINGS
@given(
    names=st.lists(_METHOD_NAME, min_size=1, max_size=3, unique=True),
    seeds=st.lists(st.integers(-5, 50), min_size=1, max_size=2, unique=True),
)
@example(names=["1", "true", "a,b"], seeds=[0, 1])
def test_every_method_name_gets_its_own_checkpoints_back(tmp_path, names, seeds):
    """Whatever the method names (ones Hydra would parse as a number, a bool or
    null, split on a comma, or interpolate), the training sweep returns each
    name's checkpoints, one per seed in order, trained by that name's function.

    Regression: 0.2.0 (919c944, #22): the sweep ran over the method names
    themselves, so Hydra reinterpreted names such as "1", "true" or "a,b"."""
    base = _fresh(tmp_path)

    def train_as(name):
        return lambda seed: _save(f"{name}\x1f{seed}")

    ckpts = _quietly(
        run_training_sweep,
        {n: train_as(n) for n in names},
        seeds,
        base / "ck",
        working_dir=str(base / "wd"),
    )
    assert list(ckpts) == names
    for n in names:
        assert [_read(p) for p in ckpts[n]] == [f"{n}\x1f{s}" for s in seeds]


# --- Cross-device checkpoint relocation ----------------------------------------

_XDEV = "xdev_src"  # the "other filesystem" the training functions save to


def _cross_device(real):
    """``os.rename``/``os.replace`` as across filesystems: EXDEV for a file
    under the other filesystem's directory, the real call for anything else."""

    @functools.wraps(real)
    def call(src, dst, *args, **kwargs):
        if _XDEV in os.fspath(src):
            raise OSError(errno.EXDEV, "Invalid cross-device link", os.fspath(src))
        return real(src, dst, *args, **kwargs)

    return call


@pytest.mark.usefixtures("cleandir")
@_SWEEP_SETTINGS
@given(
    payloads=st.lists(st.binary(max_size=64), min_size=1, max_size=4),
    n_methods=st.integers(1, 2),
    where=st.sampled_from(["run dir", "elsewhere"]),
)
@example(payloads=[b"weights", b"\x00\xff"], n_methods=1, where="run dir")
@example(payloads=[b"weights", b"\x00\xff"], n_methods=1, where="elsewhere")
def test_checkpoints_are_relocated_across_filesystems(
    tmp_path, payloads, n_methods, where
):
    """When the training functions save on another filesystem than the
    checkpoint directory (a rename there fails with EXDEV), every checkpoint
    still arrives byte for byte. One saved in the run's own directory is
    moved, its source gone; one saved elsewhere is the caller's, copied and
    kept.

    Regression: 0.4.0 (cf10162, #49): checkpoints were moved with os.replace,
    which raises on a cross-device move."""
    base = _fresh(tmp_path)
    src_dir = base / _XDEV
    src_dir.mkdir()
    seeds = list(range(len(payloads)))
    sources = []

    def train_as(i):
        def train(seed):
            # Under the run's own dir, a subdir of the other filesystem's
            # name: mushin's own writes in the run dir rename as usual.
            parent = Path(_XDEV) if where == "run dir" else src_dir
            parent.mkdir(exist_ok=True)
            path = parent / f"m{i}_s{seed}.bin"
            path.write_bytes(payloads[seed])
            sources.append(path.resolve())
            return str(path)

        return train

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(os, "rename", _cross_device(os.rename))
        mp.setattr(os, "replace", _cross_device(os.replace))
        ckpts = _quietly(
            run_training_sweep,
            {f"m{i}": train_as(i) for i in range(n_methods)},
            seeds,
            base / "ck",
            working_dir=str(base / "wd"),
        )
    for paths in ckpts.values():
        assert [Path(p).read_bytes() for p in paths] == payloads
    assert sources
    if where == "run dir":
        assert not any(p.exists() for p in sources)
    else:
        assert sorted(p.read_bytes() for p in sources) == sorted(payloads * n_methods)


# --- The resume fingerprint of the methods mapping ------------------------------


def _train_v1(seed):
    return _save(f"v1:{seed}")


def _train_v2(seed):
    return _save(f"v2:{seed}")


def _train_tagged(seed, tag):
    return _save(f"tagged-{tag}:{seed}")


class _Trainer:
    """A callable object: no source of its own, identified by class and state."""

    def __init__(self, tag):
        self.tag = tag

    def __call__(self, seed):
        return _save(f"obj-{self.tag}:{seed}")


# Training functions and what each writes, by kind: plain functions with
# different bodies, partials differing only in a bound argument, and callable
# objects differing only in state.
_IMPLEMENTATIONS = {
    "v1": _train_v1,
    "v2": _train_v2,
    "tagged-a": functools.partial(_train_tagged, tag="a"),
    "tagged-b": functools.partial(_train_tagged, tag="b"),
    "obj-a": _Trainer("a"),
    "obj-b": _Trainer("b"),
}
_METHODS = st.dictionaries(
    st.sampled_from("abc"), st.sampled_from(sorted(_IMPLEMENTATIONS)), min_size=1
)


@st.composite
def _first_and_resumed(draw):
    """The methods of a first sweep and of its resume: the same mapping, or
    one with its methods reordered, renamed, re-implemented, added or removed."""
    first = draw(_METHODS)
    edit = draw(st.sampled_from(["same", "reorder", "rename", "edit", "other"]))
    if edit == "same":
        second = dict(first)
    elif edit == "reorder":
        second = dict(reversed(list(first.items())))
    elif edit == "rename":
        second = {f"{n}{n}": impl for n, impl in first.items()}
    elif edit == "edit":
        name = draw(st.sampled_from(sorted(first)))
        second = {**first, name: draw(st.sampled_from(sorted(_IMPLEMENTATIONS)))}
    else:
        second = draw(_METHODS)
    return first, second


def _methods(labels: dict[str, str]):
    # The implementations themselves, not wrappers: a wrapper would be what the
    # fingerprint identifies.
    return {n: _IMPLEMENTATIONS[label] for n, label in labels.items()}


# A name that embeds the first method's "name:identity" and the separator
# before the next: {"a": v1, "b": v2} and {"a:<v1's identity>,b": v2} were
# fingerprinted from one text, so a resume reused v1's checkpoints for v2.
_EMBEDDING = f"a:{_method_identities({'a': _train_v1})[0]['a']},b"


@pytest.mark.usefixtures("cleandir")
@settings(_SWEEP_SETTINGS, max_examples=8)  # two sweeps an example
@given(
    case=_first_and_resumed(),
    seeds=st.lists(st.integers(0, 9), min_size=1, max_size=2, unique=True),
)
@example(case=({"a": "v1", "b": "v2"}, {"b": "v2", "a": "v1"}), seeds=[0])
@example(case=({"m": "v1"}, {"m": "v2"}), seeds=[0])
@example(case=({"m": "tagged-a"}, {"m": "tagged-b"}), seeds=[0])
@example(case=({"m": "obj-a"}, {"m": "obj-b"}), seeds=[0])
@example(case=({"a": "v1", "b": "v2"}, {_EMBEDDING: "v2"}), seeds=[0])
def test_resuming_with_other_methods_returns_what_a_fresh_sweep_would(
    tmp_path, case, seeds
):
    """A training sweep resumed with the methods mapping renamed, reordered,
    re-implemented (a function body, a partial's bound arguments, an object's
    state) or resized returns, for every method, the checkpoints that method's
    own function writes, as a fresh sweep would; resumed with the very same
    mapping, it trains nothing again.

    Regression: 0.10.1 (b0ae7e0, #145): cells were keyed by method index and
    seed only, so a resume silently reused checkpoints trained by other code
    or under another method's name. And the fingerprint joined
    ``name:identity`` pairs by ``,``, which a name may hold, so a name that
    embeds another method's pair read as that mapping (``_EMBEDDING``)."""
    first, second = case
    base = _fresh(tmp_path)
    run = functools.partial(
        _quietly,
        run_training_sweep,
        seeds=seeds,
        ckpt_dir=base / "ck",
        working_dir=str(base / "wd"),
    )
    run(_methods(first))
    _SAVED.clear()
    ckpts = run(_methods(second), resume=True)
    assert list(ckpts) == list(second)
    for name, label in second.items():
        assert [_read(p) for p in ckpts[name]] == [f"{label}:{s}" for s in seeds]
    if list(first.items()) == list(second.items()):
        assert _SAVED == []  # nothing trained again


# --- Study: the evaluation side -----------------------------------------------


class _Valued(torch.nn.Module):
    """A model whose every prediction is one number, so a battery averaging
    predictions scores it exactly that number."""

    def __init__(self, value: float):
        super().__init__()
        self.register_buffer("value", torch.tensor(float(value), dtype=torch.float64))

    def forward(self, x):
        return self.value.expand(x.shape[0])


class _MeanPrediction(torchmetrics.Metric):
    def __init__(self):
        super().__init__()
        self.add_state("total", torch.tensor(0.0, dtype=torch.float64), "sum")
        self.add_state("count", torch.tensor(0), "sum")

    def update(self, preds, target):
        self.total += preds.sum()
        self.count += preds.numel()

    def compute(self):
        return self.total / self.count


def _passthrough(model, x):
    out = model(x)
    return out, out


_VALUED = Task(
    battery=lambda *a, **k: {"score": _MeanPrediction()},
    predict_fn=_passthrough,
    requires_num_classes=False,
)
_LOADER = DataLoader(TensorDataset(torch.zeros(4, 1), torch.zeros(4)), batch_size=2)


def _load_valued(path: str) -> _Valued:
    return _Valued(float(_read(path)))


@pytest.mark.usefixtures("cleandir")
@_SWEEP_SETTINGS
@given(
    seeds=st.lists(st.integers(-1000, 1000), min_size=2, max_size=4, unique=True),
    n_methods=st.integers(2, 3),
)
@example(seeds=[5, 9, 17], n_methods=2)
@example(seeds=[1, 0], n_methods=2)
def test_a_study_labels_each_score_with_the_seed_that_trained_it(
    tmp_path, seeds, n_methods
):
    """A ``Study`` labels its seed coordinate with the seeds it trained with,
    in order, and the score at (method, seed) is that method's model trained
    with that seed.

    Regression: 0.4.0 (cf10162, #49): the seed coordinate was 0..n-1 whatever
    seeds the study trained with."""
    base = _fresh(tmp_path)

    def train_as(i):
        # The model's score encodes the method and the seed that trained it.
        return lambda seed: _save(str(10_000 * i + seed))

    names = [f"m{i}" for i in range(n_methods)]
    study = Study(
        {name: train_as(i) for i, name in enumerate(names)},
        _load_valued,
        seeds,
        _LOADER,
        task=_VALUED,
        test="welch",
        working_dir=str(base),
    )
    data = _quietly(study.run).data
    assert data["seed"].values.tolist() == seeds
    for i, name in enumerate(names):
        for s in seeds:
            score = data["score"].sel({"method": name, "seed": s})
            assert float(score) == 10_000 * i + s


@settings(deadline=None)
@given(
    empty=st.sampled_from([{}, OrderedDict()]),
    test=st.sampled_from(available_tests()),
    correction=st.sampled_from(available_corrections()),
    alpha=st.floats(1e-4, 0.5),
    task=st.sampled_from(["classification", "regression", _VALUED]),
)
@example(
    empty={}, test="wilcoxon", correction="holm", alpha=0.05, task="classification"
)
def test_a_study_with_no_checkpoints_is_refused_before_anything_loads(
    empty, test, correction, alpha, task
):
    """Whatever else it is given, a study of an empty checkpoints mapping is
    refused when it is built (and by the shared evaluation core) with an error
    that says so, before anything is loaded; a ``Study`` holding neither
    methods nor checkpoints refuses to run with a ``RuntimeError``, not an
    assertion.

    Regression: 0.2.0 (919c944, #22): an empty mapping reached the evaluation
    and failed on an internal StopIteration, and the missing-checkpoints guard
    was an assert (stripped under `python -O`)."""
    loaded = []

    def load_fn(path):
        loaded.append(path)
        return _Valued(0.0)

    kwargs = dict(test=test, correction=correction, alpha=alpha, task=task)
    with pytest.raises(ValueError, match="checkpoints`? must not be empty"):
        Study.from_checkpoints(empty, load_fn, _LOADER, num_classes=3, **kwargs)
    with pytest.raises(ValueError, match="checkpoints`? must not be empty"):
        evaluate_checkpoints(
            empty, load_fn, _LOADER, task, 3, test, alpha, correction=correction
        )
    with pytest.raises(RuntimeError, match="no checkpoints to evaluate"):
        Study(None, load_fn, None, _LOADER, num_classes=3, **kwargs).run()
    assert loaded == []
