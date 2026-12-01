# Copyright 2023, MASSACHUSETTS INSTITUTE OF TECHNOLOGY
# SPDX-License-Identifier: MIT
"""Property tests for the remaining fixed bugs of the launchers area: the
console mushin prints to, the accelerator provenance records, the tuning
pins, and the working directory each launched cell runs in.
"""

from __future__ import annotations

import contextlib
import io
import json
import string
import tempfile
import warnings
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest
from hypothesis import HealthCheck, example, given, settings
from hypothesis import strategies as st

from mushin import multirun
from mushin.workflows import MultiRunMetricsWorkflow

# `tmp_path` is shared by every example of a test, so each example makes its
# own directory under it.
_PER_EXAMPLE_DIRS = settings(
    deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture]
)


def _fresh(tmp_path) -> Path:
    return Path(tempfile.mkdtemp(dir=tmp_path))


# --- the console (#272) ---------------------------------------------------------

# Encodings a console or a pipe reports: a Windows pipe's ANSI code page, an
# old console's OEM one, an ASCII locale, Japanese Windows, and UTF-8.
_CONSOLE_ENCODINGS = st.sampled_from(
    ["ascii", "cp1252", "cp437", "latin-1", "cp932", "utf-8"]
)


def _fits(char, encoding) -> bool:
    try:
        char.encode(encoding)
    except UnicodeEncodeError:
        return False
    return True


@given(
    text=st.text(),
    encoding=_CONSOLE_ENCODINGS,
    errors=st.sampled_from(["strict", "replace", "backslashreplace"]),
)
@example(text="α = 0.1", encoding="cp1252", errors="strict")  # a metric name
@example(text="Zürich", encoding="ascii", errors="strict")
def test_mushins_console_output_never_fails_and_loses_no_character(
    text, encoding, errors
):
    """Whatever text mushin prints, on a console of any encoding and error
    handler, the print succeeds, and what reaches the console is the text
    with each character the encoding lacks written as its backslash escape
    (``\\u03b1``) and every other character as itself.

    Regression: 0.17.0 (#272): mushin printed with `print()`, which raised
    `UnicodeEncodeError` on such a console (a Windows pipe in cp1252, a
    cp437 console, ``PYTHONIOENCODING=ascii``), so `show`, `diff` and the
    dry-run preview failed over one accented metric name."""
    from mushin._console import echo

    raw = io.BytesIO()
    stream = io.TextIOWrapper(raw, encoding=encoding, errors=errors, newline="")
    echo(text, file=stream, end="")
    stream.flush()
    escape = lambda c: c.encode("ascii", "backslashreplace").decode("ascii")  # noqa: E731
    expected = "".join(c if _fits(c, encoding) else escape(c) for c in text)
    # Compared as the console's bytes: a code page may map two characters to
    # one (cp932 writes U+00A2 as U+FFE0's bytes), which is the console's
    # rendering, not mushin's.
    assert raw.getvalue() == expected.encode(encoding)


_JSON_ENCODINGS = st.sampled_from(
    ["utf-8", "utf-8-sig", "utf-16", "utf-16-le", "utf-16-be", "utf-32", "utf-32-le"]
)


@_PER_EXAMPLE_DIRS
@given(
    metrics=st.dictionaries(
        st.text(min_size=1, max_size=8),
        st.floats(allow_nan=False, allow_infinity=False),
        min_size=1,
        max_size=4,
    ),
    encoding=_JSON_ENCODINGS,
    lead=st.sampled_from(["", "\n", " \r\n"]),
)
@example(metrics={"Zürich": 1.0}, encoding="utf-16", lead="")
def test_the_default_metric_loader_reads_a_json_file_in_any_unicode_encoding(
    tmp_path, metrics, encoding, lead
):
    """A JSON metrics file a user names, written in UTF-8, UTF-16 or UTF-32,
    with or without a byte-order mark or leading whitespace, reads back as
    the metrics it holds through the default `metric_load_fn`.

    Regression: 0.17.0 (#272): a file with a byte-order mark or in UTF-16
    was not taken for JSON and went to `torch.load`, which failed."""
    from mushin.workflows import MultiRunMetricsWorkflow

    path = _fresh(tmp_path) / "my_metrics.json"
    path.write_bytes((lead + json.dumps(metrics, ensure_ascii=False)).encode(encoding))
    assert MultiRunMetricsWorkflow.metric_load_fn(path) == metrics


# --- the accelerator provenance records (#150) ---------------------------------


def _fake_torch(*, cuda_initialized, mps):
    """A loaded torch as `_accelerator` reads it: CUDA initialized by the
    task or not, and an MPS backend that is missing, unavailable or
    available."""
    backends = SimpleNamespace(cudnn=SimpleNamespace(is_available=lambda: False))
    if mps != "missing":
        backends.mps = SimpleNamespace(is_available=lambda: mps == "available")
    return SimpleNamespace(
        version=SimpleNamespace(cuda="12.1" if cuda_initialized else None),
        backends=backends,
        cuda=SimpleNamespace(
            is_initialized=lambda: cuda_initialized,
            get_device_name=lambda i: "NVIDIA A100",
        ),
    )


_SYSCTL = st.one_of(
    st.just(OSError("no sysctl")),  # off macOS
    st.tuples(
        st.integers(min_value=0, max_value=2),  # sysctl's return code
        st.one_of(
            st.sampled_from(
                ["Apple M1", "Apple M5 Max", "Intel(R) Core(TM) i9-9980HK CPU", ""]
            ),
            st.text(max_size=20),
        ),
    ),
)


@given(
    cuda_initialized=st.booleans(),
    mps=st.sampled_from(["missing", "unavailable", "available"]),
    sysctl=_SYSCTL,
    machine=st.sampled_from(["arm64", "x86_64"]),
)
@example(
    cuda_initialized=False, mps="available", sysctl=(0, "Apple M5"), machine="arm64"
)
@example(
    cuda_initialized=False,
    mps="available",
    sysctl=(0, "Intel(R) Core(TM) i9-9980HK CPU"),
    machine="x86_64",
)
def test_the_accelerator_record_names_the_device_the_run_had(
    cuda_initialized, mps, sysctl, machine
):
    """Provenance names the CUDA device once the task initialized CUDA;
    otherwise, when MPS is available, ``mps (<chip>)``, where the chip is
    the Apple chip sysctl reports, or the CPU architecture when sysctl names
    no Apple chip; and no device only when neither is there.

    Regression: 0.11.0 (#150): only CUDA was queried, so an Apple Silicon
    run's record said ``device: null``; its review: an Intel Mac exposing
    MPS must not be recorded as an Apple chip."""
    from mushin import _provenance

    def run(*args, **kwargs):
        if isinstance(sysctl, BaseException):
            raise sysctl
        code, out = sysctl
        return SimpleNamespace(returncode=code, stdout=out + "\n")

    torch = _fake_torch(cuda_initialized=cuda_initialized, mps=mps)
    with (
        mock.patch.object(_provenance, "_loaded_torch", lambda: torch),
        mock.patch.object(_provenance.subprocess, "run", run),
        mock.patch.object(_provenance.platform, "machine", lambda: machine),
    ):
        device = _provenance._accelerator()["device"]
    if cuda_initialized:
        assert device == "NVIDIA A100"
    elif mps == "available":
        apple = (
            not isinstance(sysctl, BaseException)
            and sysctl[0] == 0
            and sysctl[1].strip().startswith("Apple")
        )
        assert device == f"mps ({sysctl[1].strip() if apple else machine})"
    else:
        assert device is None


_QUERY_ERRORS = st.sampled_from(
    [
        # cuDNN loaded at another version than torch was built with.
        RuntimeError("cuDNN version incompatibility"),
        # A torch another thread of a threaded launcher is still importing.
        AttributeError("partially initialized module 'torch'"),
        AssertionError("Torch not compiled with CUDA enabled"),
    ]
)


def _torch_whose_queries_fail(failing, error):
    """A loaded torch with CUDA initialized and cuDNN present, each of whose
    ``cuda``, ``cudnn`` and ``device`` queries raises ``error`` when named in
    ``failing``."""

    def answer(field, value):
        def query(*args):
            if field in failing:
                raise error
            return value

        return query

    class Version:
        cuda = property(lambda self: answer("cuda", "12.1")())

    return SimpleNamespace(
        version=Version(),
        backends=SimpleNamespace(
            cudnn=SimpleNamespace(
                is_available=lambda: True, version=answer("cudnn", 90100)
            ),
            mps=SimpleNamespace(is_available=lambda: False),
        ),
        cuda=SimpleNamespace(
            is_initialized=lambda: True,
            get_device_name=answer("device", "NVIDIA A100"),
        ),
    )


@given(
    failing=st.sets(st.sampled_from(["cuda", "cudnn", "device"])),
    error=_QUERY_ERRORS,
)
@example(failing={"cudnn"}, error=RuntimeError("cuDNN version incompatibility"))
def test_a_failed_accelerator_query_is_recorded_as_failed_and_not_kept(failing, error):
    """Whichever of the accelerator's queries raise, the record holds every
    other answer, None for each that failed, and an ``error`` naming exactly
    those fields and why; and such a record is not kept for the worker's
    later cells, which ask again.

    Regression: none released; found in review. A failed query left its
    field None with no reason, which the record's own docstring defines as a
    CPU-only build or no device, and the answer was cached for every later
    cell of the worker."""
    from mushin import _provenance

    torch = _torch_whose_queries_fail(failing, error)
    answers = {"cuda": "12.1", "cudnn": 90100, "device": "NVIDIA A100"}
    with (
        mock.patch.object(_provenance, "_loaded_torch", lambda: torch),
        mock.patch.object(_provenance, "_ACCELERATOR_SEEN", {}) as seen,
    ):
        record = _provenance._seen_accelerator()
        kept = dict(seen)
    for field, value in answers.items():
        assert record[field] == (None if field in failing else value)
    if failing:
        reason = f"{type(error).__name__}: {error}"
        assert record["error"] == "; ".join(
            f"{field}: {reason}" for field in answers if field in failing
        )
        assert kept == {}
    else:
        assert "error" not in record
        assert kept == {True: record}


# --- tuning pins (#118) ---------------------------------------------------------

_KEY = "found_max_device_batch"
_JUNK = st.one_of(
    st.none(),
    st.text(string.ascii_letters, min_size=1, max_size=6),
    st.lists(st.integers(), max_size=3),
    st.dictionaries(
        st.text(string.ascii_letters, min_size=1, max_size=3), st.integers(), max_size=2
    ),
)
# A pin no tuner could have written: its top level a list, a mapping without
# the key, or the key holding no usable batch size (a tuner writes an
# integer >= 1: not a float to truncate, a bool, or a string to parse).
_MALFORMED_BATCH_PINS = st.one_of(
    st.lists(st.integers(), max_size=3),
    st.dictionaries(
        st.sampled_from(["batch", "lr", "found_max"]), st.integers(), max_size=2
    ),
    _JUNK.map(lambda v: {_KEY: v}),
    st.integers(max_value=0).map(lambda v: {_KEY: v}),
    st.sampled_from([64.5, 64.0, True, "64", float("inf")]).map(lambda v: {_KEY: v}),
)
# A learning rate no tuner could have written: not a number, or one that is
# not finite and > 0.
_MALFORMED_LEARNING_RATES = st.one_of(
    _JUNK,
    st.sampled_from([float("inf"), float("-inf"), float("nan"), True, "0.001"]),
    st.floats(max_value=0.0) | st.integers(max_value=0),
)


class _Module:
    batch_size = 2
    lr = 0.1


def _pinned(tmp_path, content) -> Path:
    import yaml

    path = _fresh(tmp_path) / "pin.yaml"
    path.write_text(yaml.safe_dump(content))
    return path


@pytest.fixture
def no_search(monkeypatch):
    """Lightning's tuners, made to fail the test if a pin is not used."""
    import pytorch_lightning  # noqa: F401 - declared: must import, not skip
    from pytorch_lightning.tuner.tuning import Tuner

    def searched(*args, **kwargs):
        raise AssertionError("searched instead of refusing the pin")

    monkeypatch.setattr(Tuner, "scale_batch_size", searched)
    monkeypatch.setattr(Tuner, "lr_find", searched)


@_PER_EXAMPLE_DIRS
@given(content=_MALFORMED_BATCH_PINS)
@example(content=[1, 2])  # the reported case: a YAML list, not a mapping
@example(content={_KEY: "x"})
def test_a_malformed_batch_pin_is_refused_with_how_to_recover(
    tmp_path, no_search, content
):
    """A batch-size pin file whose content no tuner wrote (a list, a mapping
    without the size, a size that is not a positive number) is refused with
    an error that says to delete it or pass ``retune=True``, before any
    search and never as an opaque `TypeError`.

    Regression: 0.10.0 (313bed0, #118): `_read_pin` took `dict(...)` of the
    file, so a list raised an opaque `TypeError` before the friendly guard."""
    from mushin._tuning import tune_batch_size

    with pytest.raises(ValueError, match="delete it or pass retune=True"):
        tune_batch_size(
            SimpleNamespace(callbacks=[]),
            _Module(),
            None,
            effective_batch_size=4,
            num_devices=1,
            pin_path=_pinned(tmp_path, content),
        )


@_PER_EXAMPLE_DIRS
@given(value=_MALFORMED_LEARNING_RATES)
@example(value=[0.001])
@example(value=float("nan"))
def test_a_malformed_learning_rate_pin_is_refused_with_how_to_recover(
    tmp_path, no_search, value
):
    """A learning-rate pin whose value is not a finite number > 0 is refused
    with an error that says to delete it or pass ``retune=True``, as a batch
    pin's is, before any search.

    Regression: none released; found by this property (the batch pin got
    this error in 0.10.1, #147; the learning-rate pin float()ed its value
    unguarded, so a list, a mapping or null raised TypeError, and a word a
    bare ValueError)."""
    from mushin._tuning import tune_learning_rate

    with pytest.raises(ValueError, match="delete it or pass retune=True"):
        tune_learning_rate(
            SimpleNamespace(callbacks=[]),
            _Module(),
            None,
            pin_path=_pinned(tmp_path, {"learning_rate": value}),
        )


def _tune(tuner, pin_path):
    """Run ``tuner`` ("batch" or "lr") against the pin at ``pin_path``."""
    from mushin._tuning import tune_batch_size, tune_learning_rate

    if tuner == "batch":
        return tune_batch_size(
            SimpleNamespace(callbacks=[]),
            _Module(),
            None,
            effective_batch_size=4,
            num_devices=1,
            pin_path=pin_path,
        )
    return tune_learning_rate(
        SimpleNamespace(callbacks=[]), _Module(), None, pin_path=pin_path
    )


@pytest.mark.parametrize(
    ("tuner", "key", "value"),
    [
        ("batch", _KEY, True),
        ("batch", _KEY, False),
        ("batch", _KEY, 64.0),
        ("batch", _KEY, 64.5),
        ("lr", "learning_rate", True),
    ],
)
def test_a_pin_of_a_type_no_tuner_writes_is_refused(
    tmp_path, no_search, tuner, key, value
):
    """A pinned value must be of the type a tuner writes: a batch size an
    int >= 1, a learning rate an int or float. A bool (YAML's ``true``,
    which int() and float() read as 1) is neither, and a float batch size
    is refused whole or not, rather than truncated."""
    with pytest.raises(ValueError, match="delete it or pass retune=True"):
        _tune(tuner, _pinned(tmp_path, {key: value}))


@pytest.mark.parametrize(("pinned", "used"), [(1, 1.0), (0.003, 0.003)])
def test_a_learning_rate_pin_holding_an_int_or_a_float_is_used(
    tmp_path, no_search, pinned, used
):
    """A learning-rate pin holding an int is a number too, and is used as
    its float."""
    module = _Module()
    from mushin._tuning import tune_learning_rate

    pin = tune_learning_rate(
        SimpleNamespace(callbacks=[]),
        module,
        None,
        pin_path=_pinned(tmp_path, {"learning_rate": pinned}),
    )
    assert pin.learning_rate == used and type(pin.learning_rate) is float
    assert module.lr == used


@_PER_EXAMPLE_DIRS
@given(
    value=st.one_of(
        st.integers(),
        st.floats(),
        st.text(string.ascii_letters, min_size=1),
        st.booleans(),
    ),
    tuner=st.sampled_from(["batch", "lr"]),
)
@example(value=64, tuner="batch")
@example(value="just a string", tuner="lr")
def test_a_pin_holding_a_bare_value_is_refused_with_how_to_recover(
    tmp_path, no_search, value, tuner
):
    """A pin file whose top level is a bare value (``64``) is refused as
    any other malformed pin is.

    Regression: none released; found by this property (#118 covered a list
    at the top level, not a scalar, which the YAML read refused with an
    OSError: "Invalid loaded object type")."""
    with pytest.raises(ValueError, match="delete it or pass retune=True"):
        _tune(tuner, _pinned(tmp_path, value))


# Files that are not YAML a config can be built from: bytes that are not
# UTF-8, YAML that does not parse, tags whose value cannot be constructed
# (PyYAML raises IndexError and AttributeError for these), and a document
# nested past what OmegaConf builds.
_NOT_YAML = st.one_of(
    st.sampled_from(
        [
            b"\xff\xfe\x00",
            b"found_max_device_batch: [unclosed",
            b"learning_rate: 0.1\n  bad: indent",
            b"!!int",
            b"a: !!timestamp x",
            b"!!python/name:os.system",
            b"[" * 600,
            b"a: b: c",
        ]
    ),
    st.binary(max_size=40),
)


@_PER_EXAMPLE_DIRS
@given(content=_NOT_YAML, tuner=st.sampled_from(["batch", "lr"]))
@example(content=b"!!int", tuner="batch")
@example(content=b"\xff\xfe\x00", tuner="lr")
def test_a_pin_that_is_not_yaml_is_refused_with_how_to_recover(
    tmp_path, no_search, content, tuner
):
    """Whatever bytes a pin file holds, a tuner either uses the pin or
    refuses it with the error that says to delete it or pass
    ``retune=True``, chained from why the file could not be read; never
    with a parser's own exception, whatever its type.

    Regression: none released; found in review: the YAML read let PyYAML's
    and OmegaConf's errors through, of any type (IndexError for an empty
    ``!!int``, AttributeError for a malformed ``!!timestamp``)."""
    from mushin._hydra import YamlReadError

    path = _fresh(tmp_path) / "pin.yaml"
    path.write_bytes(content)
    try:
        _tune(tuner, path)
    except ValueError as exc:
        assert "delete it or pass retune=True" in str(exc)
        cause = exc.__cause__
        assert cause is None or isinstance(cause, (OSError, YamlReadError))
    # A pin these bytes hold by chance is used: nothing more to check.


@pytest.mark.parametrize("tuner", ["batch", "lr"])
def test_a_pin_path_that_cannot_be_read_is_refused_with_how_to_recover(
    tmp_path, no_search, tuner
):
    """A pin path that exists but cannot be read as a file (a directory) is
    refused, chained from the OSError, rather than searched over or raised
    as the OSError alone."""
    (tmp_path / "pin.yaml").mkdir()
    with pytest.raises(ValueError, match="delete it or pass retune=True") as info:
        _tune(tuner, tmp_path / "pin.yaml")
    assert isinstance(info.value.__cause__, OSError)


# --- each cell in its own working directory (#82) ------------------------------


def _marking_task(x):
    # Written into the working directory the cell runs in.
    Path("ran_here.txt").write_text(str(x))
    return dict(v=float(x))


@settings(
    max_examples=4,  # each example runs a sweep
    deadline=None,
    suppress_health_check=[HealthCheck.function_scoped_fixture],
)
@given(
    xs=st.lists(
        st.integers(min_value=-100, max_value=100), min_size=1, max_size=3, unique=True
    ),
    version_base=st.sampled_from(["1.1", "1.2", "1.3", None]),
)
@example(xs=[1, 2], version_base="1.1")  # the reported case
def test_each_cell_runs_in_its_own_dir_without_hydras_chdir_warning(
    tmp_path, xs, version_base
):
    """Under any ``version_base``, a sweep runs each cell in its own job dir
    (its files land there, and its metrics are its own) and Hydra issues no
    warning that it will stop changing the working directory.

    Regression: 0.6.0 (66fb7dd, #82): `run` left ``hydra.job.chdir`` unset,
    so every sweep emitted Hydra's "Future Hydra versions will no longer
    change working directory at job runtime" deprecation warning."""
    from mushin import multirun
    from mushin.workflows import MultiRunMetricsWorkflow

    class Marking(MultiRunMetricsWorkflow):
        task = staticmethod(_marking_task)

    base = _fresh(tmp_path)
    wf = Marking()
    # Contained: a cell that ran in the process's cwd would write here.
    with contextlib.chdir(base), warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        wf.run(x=multirun(xs), working_dir=str(base / "wd"), version_base=version_base)
    assert not [w for w in seen if "working directory" in str(w.message)]
    marks = sorted(int(p.read_text()) for p in (base / "wd").glob("*/ran_here.txt"))
    assert marks == sorted(xs)
    assert not (base / "ran_here.txt").exists()
    assert wf.to_xarray()["v"].values.tolist() == [float(x) for x in xs]


# --- the caller's HydraConfig survives a sweep (found here) -------------------


class _Leaves(MultiRunMetricsWorkflow):
    @staticmethod
    def task(a):
        return dict(m=float(a))


def _caller_hydra_config(job_name: str):
    """The HydraConfig a `@hydra.main` app has installed while its body runs."""
    from hydra.conf import HydraConf
    from omegaconf import OmegaConf

    cfg = OmegaConf.create({"hydra": OmegaConf.structured(HydraConf)})
    cfg.hydra.job.name = job_name
    return cfg


@pytest.mark.parametrize(
    "launcher_kwargs",
    [
        pytest.param({}, id="basic"),
        pytest.param(
            dict(launcher="joblib", launcher_config={"n_jobs": 2}), id="joblib-2"
        ),
        pytest.param(
            dict(launcher="joblib", launcher_config={"n_jobs": 1}), id="joblib-1"
        ),
        pytest.param(
            dict(
                launcher="joblib",
                launcher_config={"n_jobs": 2, "backend": "threading"},
            ),
            id="joblib-threading",
        ),
    ],
)
@settings(_PER_EXAMPLE_DIRS, max_examples=4)  # each example runs two sweeps
@given(
    caller=st.none() | st.text(string.ascii_letters, min_size=1, max_size=8),
    in_app=st.booleans(),
)
@example(caller=None, in_app=False)
@example(caller="app", in_app=True)
def test_a_sweep_leaves_the_callers_hydra_config_as_it_found_it(
    tmp_path, launcher_kwargs, caller, in_app
):
    """Whatever Hydra state the calling process holds (no HydraConfig, or
    an app's own, and Hydra initialized or not, as inside a `@hydra.main`
    app's body), two run()s in a row leave it as it was, under every
    launcher, one that runs its jobs in the caller's process (joblib with
    ``n_jobs=1``, or with its threading backend where the plugin honours
    it) included: the same HydraConfig config, the same ConfigStore, and the
    same GlobalHydra holding the same Hydra (or none). The second run() is
    the proof that the first left Hydra fit to launch again.

    Regression: unreleased (found with this property): joblib's in-process
    job installs the driver's whole Singleton state, a deep copy, so
    run(launcher="joblib", launcher_config={"n_jobs": 1}) left the sweep's
    HydraConfig installed in the caller's process, and a later read of a
    `${hydra:...}` override resolved against it. Regression: 0.2.0 or
    earlier (on main, 856d5c9, and before #441 under hydra-zen's launch): a
    run() with Hydra initialized, as in an app, raised "GlobalHydra is
    already initialized"."""
    from hydra import initialize
    from hydra.core.config_store import ConfigStore
    from hydra.core.global_hydra import GlobalHydra
    from hydra.core.hydra_config import HydraConfig

    def installed():
        # Read the singleton afresh each time: a launch can replace the
        # HydraConfig object itself (joblib's in-process job restores the
        # driver's whole Singleton state), so a reference taken before the
        # run would not see what the caller sees after it.
        cfg = HydraConfig.instance().cfg
        return None if cfg is None else cfg.hydra.job.name

    saved = HydraConfig.instance().cfg
    app = (
        initialize(version_base=None, config_path=None, job_name="an_app")
        if in_app
        else contextlib.nullcontext()
    )
    try:
        with app:
            if caller is None:
                HydraConfig.instance().cfg = None
            else:
                HydraConfig.instance().set_config(_caller_hydra_config(caller))
            before = installed()
            store = ConfigStore.instance()
            global_hydra = GlobalHydra.instance()
            hydra = global_hydra.hydra
            assert (hydra is not None) == in_app
            for _ in range(2):
                _Leaves().run(
                    a=multirun([1, 2]),
                    working_dir=str(_fresh(tmp_path) / "wd"),
                    **launcher_kwargs,
                )
                assert installed() == before
                assert ConfigStore.instance() is store
                assert GlobalHydra.instance() is global_hydra
                assert GlobalHydra.instance().hydra is hydra
    finally:
        HydraConfig.instance().cfg = saved


#: A `@hydra.main` app whose body runs a sweep twice and reports its own
#: Hydra state before and after, and whether its own log still gets its lines.
_APP = """
import json, logging, os

import hydra
from hydra.core.config_store import ConfigStore
from hydra.core.global_hydra import GlobalHydra
from hydra.core.hydra_config import HydraConfig

from mushin import multirun
from mushin._hydra import patch_hydra_main_parser
from mushin.workflows import MultiRunMetricsWorkflow


class W(MultiRunMetricsWorkflow):
    @staticmethod
    def task(x):
        return dict(v=float(x))


def state():
    global_hydra = GlobalHydra.instance()
    return {
        "hydra_config": [HydraConfig.get().job.name, HydraConfig.get().runtime.output_dir],
        "global_hydra": [id(global_hydra), id(global_hydra.hydra)],
        "search_path": [
            [s.provider, s.path] for s in global_hydra.config_loader().get_sources()
        ],
        "config_store": id(ConfigStore.instance()),
        "root_handlers": [id(h) for h in logging.getLogger().handlers],
    }


@hydra.main(version_base=None)
def main(cfg):
    before = state()
    launcher = json.loads(os.environ["LAUNCHER"])
    results = []
    for i in range(2):
        w = W()
        w.run(x=multirun([1, 2]), working_dir=f"sweep{i}", **launcher)
        results.append(w.to_xarray()["v"].values.tolist())
    logging.getLogger("app").info("the app's line, after its sweeps")
    print("REPORT:" + json.dumps({"before": before, "after": state(), "results": results}))


patch_hydra_main_parser()
main()
"""


@pytest.mark.parametrize(
    "launcher",
    [
        pytest.param({}, id="basic"),
        pytest.param(
            {"launcher": "joblib", "launcher_config": {"n_jobs": 1}}, id="joblib-1"
        ),
        pytest.param(
            {"launcher": "joblib", "launcher_config": {"n_jobs": 2}}, id="joblib-2"
        ),
    ],
)
def test_a_hydra_app_runs_sweeps_and_keeps_its_own_hydra_state(tmp_path, launcher):
    """A real `@hydra.main` app whose body calls run() twice: both sweeps
    run, and afterwards the app's HydraConfig, its GlobalHydra (the same
    object, holding the same Hydra, with the same config search path), its
    ConfigStore and its logging handlers are as before, and a line it logs
    lands in its own log. Regression: on main (856d5c9), and before #441
    under hydra-zen's launch, the first run() raised "GlobalHydra is already
    initialized"."""
    import os
    import subprocess
    import sys

    script = tmp_path / "an_app.py"
    script.write_text(_APP, encoding="utf-8")
    done = subprocess.run(
        [sys.executable, str(script), f"hydra.run.dir={tmp_path / 'app_out'}"],
        cwd=tmp_path,
        env={**os.environ, "LAUNCHER": json.dumps(launcher)},
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert done.returncode == 0, done.stderr[-3000:]
    (line,) = [x for x in done.stdout.splitlines() if x.startswith("REPORT:")]
    report = json.loads(line[len("REPORT:") :])
    assert report["results"] == [[1.0, 2.0], [1.0, 2.0]]
    assert report["after"] == report["before"]
    assert report["before"]["hydra_config"] == ["an_app", str(tmp_path / "app_out")]
    log = (tmp_path / "app_out" / "an_app.log").read_text(encoding="utf-8")
    assert "the app's line, after its sweeps" in log
