# Copyright 2023, MASSACHUSETTS INSTITUTE OF TECHNOLOGY
# SPDX-License-Identifier: MIT
"""Property tests for the remaining fixed bugs of the launchers area: the
console mushin prints to, the accelerator provenance records, the tuning
pins, and the Hydra state of the process that calls run(), a `@hydra.main`
app's included. (Each cell running in its own working directory, #82, is
pinned in tests/test_regressions_hydra.py.)
"""

from __future__ import annotations

import contextlib
import io
import json
import string
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest
from hypothesis import HealthCheck, example, given, settings
from hypothesis import strategies as st

from mushin import multirun
from mushin._hydra import (
    VERSION_BASE_DEFAULT,
    forget_config,
    hydra_at_least_14,
    store_config,
    version_base_kwargs,
)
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


# --- the caller's Hydra state survives a sweep (found here) -------------------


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


#: The version bases an app's VersionBase can hold on this Hydra: Hydra 1.4
#: refuses one below 1.3, and its own is 1.4.
_VERSION_BASES = ["1.3", "1.4"] if hydra_at_least_14() else ["1.1", "1.2", "1.3"]


def _as_version_base(text: str):
    """``text`` as this Hydra's VersionBase holds a version: a string on
    Hydra 1.4, a ``packaging`` Version on Hydra 1.3."""
    if hydra_at_least_14():
        return text
    from packaging.version import Version

    return Version(text)


def _store_entries(repo, prefix: str = "") -> dict:
    """Each entry of a ConfigStore's table, by its path, as the id of the
    node stored there."""
    entries = {}
    for key, value in repo.items():
        if isinstance(value, dict):
            entries.update(_store_entries(value, f"{prefix}{key}/"))
        else:
            entries[f"{prefix}{key}"] = id(value)
    return entries


#: The launchers each sweep below runs under: Hydra's basic one, and joblib's
#: in other processes and in this one (``n_jobs=1``). No joblib launcher runs
#: its jobs on threads (tests/test_upstream_internals.py pins it).
_LAUNCHERS = [
    pytest.param({}, id="basic"),
    pytest.param(dict(launcher="joblib", launcher_config={"n_jobs": 2}), id="joblib-2"),
    pytest.param(dict(launcher="joblib", launcher_config={"n_jobs": 1}), id="joblib-1"),
]


@pytest.mark.parametrize("launcher_kwargs", _LAUNCHERS)
@settings(_PER_EXAMPLE_DIRS, max_examples=4)  # each example runs two sweeps
@given(
    caller=st.none() | st.text(string.ascii_letters, min_size=1, max_size=8),
    in_app=st.booleans(),
    version_base=st.sampled_from(_VERSION_BASES),
    job_name=st.text(string.ascii_letters, min_size=1, max_size=8),
    own_config=st.booleans(),
)
@example(caller=None, in_app=False, version_base="1.3", job_name="x", own_config=False)
@example(
    caller="app",
    in_app=True,
    version_base=_VERSION_BASES[0],
    job_name="an_app",
    own_config=True,
)
def test_a_sweep_leaves_the_callers_hydra_state_as_it_found_it(
    tmp_path, launcher_kwargs, caller, in_app, version_base, job_name, own_config
):
    """Whatever Hydra state the calling process holds (no HydraConfig, or
    an app's own; Hydra initialized or not, as inside a `@hydra.main` app's
    body; any version base and job name; a config of its own stored under
    the name run() stores its task's config under, or none), two run()s in
    a row leave it as it was, under every launcher, one that runs its jobs
    in the caller's process (joblib with ``n_jobs=1``) included: the same
    HydraConfig config, the same ConfigStore holding the same entries, the
    same GlobalHydra holding the same Hydra (or none), and the same
    VersionBase and JobRuntime holding the same version base and job name.
    The second run() is the proof that the first left Hydra fit to launch
    again.

    Regression: unreleased (found with this property): joblib's in-process
    job installs the driver's whole Singleton state, a deep copy, so
    run(launcher="joblib", launcher_config={"n_jobs": 1}) left the sweep's
    HydraConfig installed in the caller's process, and a later read of a
    `${hydra:...}` override resolved against it. Regression: 0.2.0 or
    earlier (on main, 856d5c9, and before #441 under hydra-zen's launch): a
    run() with Hydra initialized, as in an app, raised "GlobalHydra is
    already initialized". Regression: unreleased (34a40cd, found in review):
    a run() set VersionBase and JobRuntime to its own version base and job
    name and left them so, and left its task's config stored in place of
    the caller's own."""
    from hydra import initialize
    from hydra.core.config_store import ConfigStore
    from hydra.core.global_hydra import GlobalHydra
    from hydra.core.hydra_config import HydraConfig
    from hydra.core.plugins import Plugins
    from hydra.core.utils import JobRuntime
    from hydra.version import VersionBase

    def installed():
        # Read the singletons afresh each time: a launch can replace the
        # objects themselves (joblib's in-process job restores the driver's
        # whole Singleton state), so a reference taken before the run would
        # not see what the caller sees after it.
        cfg = HydraConfig.instance().cfg
        return {
            "hydra_config": None if cfg is None else cfg.hydra.job.name,
            "version_base": VersionBase.instance().version_base,
            "job_name": JobRuntime.instance().get("name"),
            "store": _store_entries(ConfigStore.instance().repo),
        }

    # Hydra stores each plugin's configs when it first scans for plugins,
    # which a process's first launch does: scanned here, before the state is
    # taken, so the store holds them already.
    Plugins.instance()
    saved = HydraConfig.instance().cfg
    version = VersionBase.instance()
    saved_version_base = version.version_base
    runtime = JobRuntime.instance()
    saved_job_name = runtime.get("name")
    app = (
        initialize(
            config_path=None,
            job_name="an_app",
            **version_base_kwargs(VERSION_BASE_DEFAULT),
        )
        if in_app
        else contextlib.nullcontext()
    )
    try:
        with app:
            if own_config:
                store_config("mushin_workflow", {"mine": 1})
            if caller is None:
                HydraConfig.instance().cfg = None
            else:
                HydraConfig.instance().set_config(_caller_hydra_config(caller))
            # As an app's `@hydra.main(version_base=...)` and its job name
            # leave them; set on the objects, as `initialize` does, which on
            # Hydra 1.4 warns of any version_base passed to it.
            version.setbase(_as_version_base(version_base))
            runtime.set("name", job_name)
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
                assert VersionBase.instance() is version
                assert JobRuntime.instance() is runtime
                assert GlobalHydra.instance() is global_hydra
                assert GlobalHydra.instance().hydra is hydra
    finally:
        HydraConfig.instance().cfg = saved
        version.version_base = saved_version_base
        runtime.set("name", saved_job_name)
        forget_config("mushin_workflow")


#: A `@hydra.main` app, run as a multirun of two jobs on Hydra's basic
#: launcher (so in one process, one after the other), each of which runs a
#: sweep twice and reports its own Hydra state before and after, and logs a
#: line before and after its sweeps: to its job's log, a FileHandler in mode
#: 'w' (`hydra.job_logging.handlers.file.mode=w`), and to a MemoryHandler
#: whose target writes `buffered.log` in its job's dir, which logging flushes
#: when the next job configures logging, or at exit.
_APP = """
import json, logging, logging.handlers, os

import hydra
from hydra import compose
from hydra.core.config_store import ConfigStore
from hydra.core.global_hydra import GlobalHydra
from hydra.core.hydra_config import HydraConfig
from hydra.core.utils import JobRuntime
from hydra.version import getbase

from mushin import multirun
from mushin._hydra import patch_hydra_main_parser
from mushin.workflows import MultiRunMetricsWorkflow


class W(MultiRunMetricsWorkflow):
    @staticmethod
    def task(x):
        return dict(v=float(x))


# The app's own config, under the name run() stores its task's config under.
ConfigStore.instance().store(name="mushin_workflow", node={"mine": 1})


def state():
    global_hydra = GlobalHydra.instance()
    hydra_config = HydraConfig.get()
    composed = compose("mushin_workflow", return_hydra_config=True)
    return {
        "hydra_config": [hydra_config.job.name, hydra_config.runtime.output_dir],
        "global_hydra": [id(global_hydra), id(global_hydra.hydra)],
        "search_path": [
            [s.provider, s.path] for s in global_hydra.config_loader().get_sources()
        ],
        "config_store": id(ConfigStore.instance()),
        "root_handlers": [id(h) for h in logging.getLogger().handlers],
        "version_base": str(getbase()),
        "job_runtime": JobRuntime.instance().get("name"),
        "composed": [
            composed.hydra.job.name,
            str(composed.hydra.runtime.version_base),
            composed.mine,
        ],
        "in_job_dir": os.path.samefile(os.getcwd(), hydra_config.runtime.output_dir),
    }


def main(cfg):
    out = HydraConfig.get().runtime.output_dir
    buffered = logging.getLogger("buffered")
    buffered.propagate = False
    buffered.addHandler(
        logging.handlers.MemoryHandler(
            capacity=1000,
            flushLevel=logging.CRITICAL,
            target=logging.FileHandler(os.path.join(out, "buffered.log"), mode="w"),
        )
    )
    for log in (logging.getLogger("app"), buffered):
        log.info("the app's line, before its sweeps")
    before = state()
    launcher = json.loads(os.environ["LAUNCHER"])
    results = []
    for i in range(2):
        w = W()
        w.run(
            x=multirun([1, 2]), working_dir=os.path.join(out, f"sweep{i}"), **launcher
        )
        results.append(w.to_xarray()["v"].values.tolist())
    for log in (logging.getLogger("app"), buffered):
        log.info("the app's line, after its sweeps")
    print("REPORT:" + json.dumps({"before": before, "after": state(), "results": results}))


version_base = os.environ["APP_VERSION_BASE"]
patch_hydra_main_parser()
hydra.main(**({"version_base": version_base} if version_base else {}))(main)()
"""


@pytest.mark.parametrize("launcher", _LAUNCHERS)
def test_a_hydra_app_runs_sweeps_and_keeps_its_own_hydra_state(tmp_path, launcher):
    """A real `@hydra.main` app, run as a multirun of two jobs in one
    process, each of whose bodies calls run() twice: every sweep runs, and
    afterwards each job's HydraConfig, its GlobalHydra (the same object,
    holding the same Hydra, with the same config search path), its
    ConfigStore (and the config the app stored under run()'s config name),
    its version base and job name (what a `compose` reads too) and its
    logging handlers are as before; each line it logs before and after its
    sweeps lands in its own log, opened in mode 'w', and through a
    MemoryHandler; and the second job starts as the first did, with the
    app's job name, version base and working directory.

    Regression: on main (856d5c9), and before #441 under hydra-zen's
    launch, the first run() raised "GlobalHydra is already initialized".
    Regression: unreleased (34a40cd, found in review): the launch closed the
    app's handlers and put them back closed, and a closed mode-'w'
    FileHandler never reopens, nor does a MemoryHandler get its target back,
    so the app's later lines were lost with no error; and the launch left
    VersionBase and JobRuntime as it set them, so the app's next job was
    named after the sweep, logged to its file, and, where the app's version
    base differed from run()'s, ran in another working directory."""
    import os
    import subprocess
    import sys

    script = tmp_path / "an_app.py"
    script.write_text(_APP, encoding="utf-8")
    env = {**os.environ, "LAUNCHER": json.dumps(launcher)}
    if hydra_at_least_14():
        # Hydra 1.4 deprecates any version_base: the app passes none, and
        # holds Hydra's own, 1.4, as run() does.
        env["APP_VERSION_BASE"] = ""
    else:
        # One that differs from run()'s ("1.3"), and under which Hydra 1.3
        # changes into each job's dir by default. Hydra 1.3 warns that this
        # default is deprecated, an error under the variable below, which
        # only the Hydra 1.4 pre-release job sets.
        env["APP_VERSION_BASE"] = "1.1"
        env.pop("HYDRA_DEPRECATION_WARNINGS_AS_ERRORS", None)
    sweep = tmp_path / "app_out"
    done = subprocess.run(
        [
            sys.executable,
            str(script),
            "--multirun",
            "+a=1,2",
            f"hydra.sweep.dir={sweep}",
            "+hydra.job_logging.handlers.file.mode=w",
        ],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert done.returncode == 0, done.stderr[-3000:]
    reports = [
        json.loads(x[len("REPORT:") :])
        for x in done.stdout.splitlines()
        if x.startswith("REPORT:")
    ]
    assert len(reports) == 2
    app_version_base = env["APP_VERSION_BASE"] or "1.4"
    for num, report in enumerate(reports):
        assert report["results"] == [[1.0, 2.0], [1.0, 2.0]]
        assert report["after"] == report["before"]
        before = report["before"]
        assert before["hydra_config"] == ["an_app", str(sweep / str(num))]
        assert before["job_runtime"] == "an_app"
        assert before["version_base"] == app_version_base
        assert before["composed"] == ["an_app", app_version_base, 1]
        # Hydra 1.3 under version_base 1.1 changes into the job's dir; 1.4
        # never does by default.
        assert before["in_job_dir"] is (not hydra_at_least_14())
        for log in ("an_app.log", "buffered.log"):
            lines = (sweep / str(num) / log).read_text(encoding="utf-8")
            assert lines.count("the app's line, before its sweeps") == 1, log
            assert lines.count("the app's line, after its sweeps") == 1, log
    assert sorted(p.name for p in sweep.iterdir() if p.is_dir()) == ["0", "1"]


#: A plain script (no Hydra app) that logs to a file of its own through
#: `logging.basicConfig(filename=..., filemode="w")`, and through a
#: MemoryHandler whose target writes `buffered.log`, which only
#: `logging.shutdown` flushes, at exit; it logs a line, runs a sweep twice,
#: and logs another. Its task logs a line of its own.
_SCRIPT = """
import json, logging, logging.handlers, os, sys

from mushin import multirun
from mushin.workflows import MultiRunMetricsWorkflow


class W(MultiRunMetricsWorkflow):
    @staticmethod
    def task(x):
        logging.getLogger("task").info("the task's line")
        return dict(v=float(x))


out = sys.argv[1]
logging.basicConfig(
    filename=os.path.join(out, "script.log"), filemode="w", level=logging.INFO
)
buffered = logging.getLogger("buffered")
buffered.propagate = False
buffered.addHandler(
    logging.handlers.MemoryHandler(
        capacity=1000,
        flushLevel=logging.CRITICAL,
        target=logging.FileHandler(os.path.join(out, "buffered.log"), mode="w"),
    )
)


def state():
    root = logging.getLogger()
    return {
        "root": [id(h) for h in root.handlers],
        "root_level": root.level,
        "buffered": [id(h) for h in buffered.handlers],
    }


for log in (logging.getLogger("script"), buffered):
    log.info("the script's line, before its sweeps")
before = state()
launcher = json.loads(os.environ["LAUNCHER"])
results = []
for i in range(2):
    w = W()
    w.run(x=multirun([1, 2]), working_dir=os.path.join(out, f"sweep{i}"), **launcher)
    results.append(w.to_xarray()["v"].values.tolist())
after = state()
for log in (logging.getLogger("script"), buffered):
    log.info("the script's line, after its sweeps")
print("REPORT:" + json.dumps({"before": before, "after": after, "results": results}))
"""


@pytest.mark.parametrize("launcher", _LAUNCHERS)
def test_a_scripts_own_logging_keeps_its_lines_through_run(tmp_path, launcher):
    """A script that is no Hydra app, logging to a file it opened in mode
    'w' and through a MemoryHandler, calls run() twice: each line it logs
    before and after the sweeps lands in its own log, once, and the
    buffered one too (flushed at exit, so the handler is listed again for
    `logging.shutdown`); its loggers hold the handlers and level they held
    before; its log gets none of Hydra's or the task's lines, which each
    job's log gets; and nothing it logs after the sweeps goes to Hydra's
    console handler on stdout.

    Regression: unreleased (found in review of d37d6a4, which fixed it
    inside a Hydra app only), and in every release before it: the launch's
    `dictConfig` closed the script's handlers, and a closed mode-'w'
    FileHandler never reopens, so the lines after run() were lost with no
    error; the root logger was left holding Hydra's console handler (the
    lines went to stdout as ``[HYDRA] ...``) at level INFO."""
    import os
    import subprocess
    import sys

    script = tmp_path / "a_script.py"
    script.write_text(_SCRIPT, encoding="utf-8")
    out = tmp_path / "out"
    out.mkdir()
    done = subprocess.run(
        [sys.executable, str(script), str(out)],
        cwd=tmp_path,
        env={**os.environ, "LAUNCHER": json.dumps(launcher)},
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert done.returncode == 0, done.stderr[-3000:]
    (report,) = [
        json.loads(x[len("REPORT:") :])
        for x in done.stdout.splitlines()
        if x.startswith("REPORT:")
    ]
    assert report["results"] == [[1.0, 2.0], [1.0, 2.0]]
    assert report["after"] == report["before"]
    for log in ("script.log", "buffered.log"):
        lines = (out / log).read_text(encoding="utf-8")
        assert lines.count("the script's line, before its sweeps") == 1, log
        assert lines.count("the script's line, after its sweeps") == 1, log
        assert "the task's line" not in lines, log
        assert "Launching 2 jobs" not in lines, log
    assert "the script's line" not in done.stdout + done.stderr
    for i in range(2):
        for num in range(2):
            job_log = out / f"sweep{i}" / str(num) / "mushin_workflow.log"
            assert "the task's line" in job_log.read_text(encoding="utf-8")


#: A plain script whose own logging goes to a file of its own (basicConfig)
#: and which logs through `my_project.sub`, so that `my_project` is only a
#: placeholder, runs a sweep twice whose config configures `my_project` (a
#: level, the job's log file, no propagation) and sets it and `hydra` to
#: DEBUG through `hydra.verbose`. Its task imports a module that adds a
#: NullHandler to its own logger, as a library does. After each run() it
#: reports each logger's state and every handler on a logger that is not
#: its own, and logs a line at INFO and one at DEBUG.
_CONFIGURED_SCRIPT = """
import json, logging, os, sys

from mushin import multirun
from mushin.workflows import MultiRunMetricsWorkflow

out = sys.argv[1]
with open(os.path.join(out, "job_lib.py"), "w", encoding="utf-8") as f:
    f.write("import logging\\n")
    f.write("logging.getLogger('job_lib').addHandler(logging.NullHandler())\\n")
sys.path.insert(0, out)


class W(MultiRunMetricsWorkflow):
    @staticmethod
    def task(x):
        import job_lib  # noqa: F401

        logging.getLogger("my_project.sub").info("the task's line")
        return dict(v=float(x))


logging.basicConfig(
    filename=os.path.join(out, "script.log"), filemode="w", level=logging.INFO
)
sub = logging.getLogger("my_project.sub")
own = {id(h) for h in logging.getLogger().handlers}
manager = logging.Logger.manager


def state(name):
    logger = manager.loggerDict.get(name)
    if not isinstance(logger, logging.Logger):
        return type(logger).__name__
    return {
        "level": logger.level,
        "propagate": logger.propagate,
        "disabled": logger.disabled,
        "filters": len(logger.filters),
        "handlers": [type(h).__name__ for h in logger.handlers],
    }


def foreign():
    loggers = {"root": logging.getLogger(), **manager.loggerDict}
    return sorted(
        [name, type(h).__name__, h.get_name()]
        for name, logger in loggers.items()
        if isinstance(logger, logging.Logger)
        for h in logger.handlers
        if id(h) not in own
    )


launcher = json.loads(os.environ["LAUNCHER"])
overrides = [
    "+hydra.job_logging.loggers.my_project.level=INFO",
    "+hydra.job_logging.loggers.my_project.handlers=[file]",
    "+hydra.job_logging.loggers.my_project.propagate=false",
    "hydra.verbose=[my_project,hydra]",
]
reports = []
before = {"sub": sub.getEffectiveLevel(), "my_project": state("my_project")}
for i in range(2):
    W().run(
        x=multirun([1, 2]),
        working_dir=os.path.join(out, f"sweep{i}"),
        overrides=overrides,
        **launcher,
    )
    reports.append(
        {
            "sub": sub.getEffectiveLevel(),
            "loggers": {
                name: state(name)
                for name in ("my_project", "hydra", "logging_example", "job_lib")
            },
            "foreign": foreign(),
        }
    )
    sub.info(f"the script's line after sweep {i}")
    sub.debug(f"the script's debug line after sweep {i}")
print("REPORT:" + json.dumps({"before": before, "after": reports}))
"""


@pytest.mark.parametrize("launcher", _LAUNCHERS)
def test_the_loggers_a_sweeps_config_configures_are_left_as_new_ones(
    tmp_path, launcher
):
    """A script logs to a file of its own through `my_project.sub` (so
    `my_project` is a placeholder), and runs twice a sweep whose config
    configures `my_project` (level INFO, the job's log file, no
    propagation) and sets `my_project` and `hydra` to DEBUG
    (`hydra.verbose`), under each launcher. After each run(): the loggers
    the sweep's config names (those two, and `logging_example`, which
    Hydra's own default sets to DEBUG) are as new loggers are (level NOTSET,
    propagating, enabled, no filters or handlers); no handler the launch
    made is left on any logger, the second run() included; `my_project.sub`
    logs at the script's level, so its INFO lines after each run() land in
    the script's own log, once, and in no job's log or the console, and
    its DEBUG lines and Hydra's go nowhere; and the NullHandler a module the
    task imports adds to its own logger, inside the job, is still there.

    Regression: unreleased (found in review of 2cb33fc): the launch's
    logging was put back only on the loggers the caller had, so a logger it
    made from a placeholder (`my_project`, `hydra`) kept the job's log file,
    its DEBUG level and `propagate=false`: the script's lines after run()
    went to the last job's log instead of its own, and the next run() took
    that file handler for the caller's and put it back after its own
    sweep."""
    import os
    import subprocess
    import sys

    script = tmp_path / "a_script.py"
    script.write_text(_CONFIGURED_SCRIPT, encoding="utf-8")
    out = tmp_path / "out"
    out.mkdir()
    done = subprocess.run(
        [sys.executable, str(script), str(out)],
        cwd=tmp_path,
        env={**os.environ, "LAUNCHER": json.dumps(launcher)},
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert done.returncode == 0, done.stderr[-3000:]
    (report,) = [
        json.loads(x[len("REPORT:") :])
        for x in done.stdout.splitlines()
        if x.startswith("REPORT:")
    ]
    import logging

    new = {
        "level": logging.NOTSET,
        "propagate": True,
        "disabled": False,
        "filters": 0,
        "handlers": [],
    }
    # Hydra's basic launcher, and joblib's with one job, run the jobs in the
    # script's process; joblib's with two, in others.
    in_process = launcher.get("launcher_config", {}).get("n_jobs", 1) == 1
    assert report["before"] == {"sub": logging.INFO, "my_project": "PlaceHolder"}
    for after in report["after"]:
        loggers = after["loggers"]
        for name in ("my_project", "hydra", "logging_example"):
            assert loggers[name] == new, name
        assert after["sub"] == logging.INFO
        if in_process:
            assert loggers["job_lib"]["handlers"] == ["NullHandler"]
            assert after["foreign"] == [["job_lib", "NullHandler", None]]
        else:
            assert after["foreign"] == []
    script_log = (out / "script.log").read_text(encoding="utf-8")
    for i in range(2):
        assert script_log.count(f"the script's line after sweep {i}") == 1
    assert "debug line" not in script_log
    assert "DEBUG" not in script_log
    assert "the task's line" not in script_log
    assert "the script's" not in done.stdout + done.stderr
    for i in range(2):
        for num in range(2):
            job_log = out / f"sweep{i}" / str(num) / "mushin_workflow.log"
            text = job_log.read_text(encoding="utf-8")
            assert "the script's" not in text
            if in_process:
                assert "the task's line" in text


#: A plain script that logs to a file of its own three ways: the root logger
#: (basicConfig), `my_app` through a handler a `dictConfig` of its own made
#: (named `app`), which a library's own `dictConfig` at import then takes
#: out of logging's tables, as mlflow's does, and `my_project.sub`, a child
#: of a logger the sweep's config configures, through a handler of its own.
#: Its task imports a library that configures its own logger with a
#: `dictConfig` of that logger alone (a named handler, no propagation), the
#: first time, and makes a logger of the sweep's own in each job (as a
#: library it imports first does), which the next job's logging config can
#: disable. It runs three sweeps: the second with Hydra's `disabled` job
#: and Hydra logging, and the third with configs that disable every logger
#: that exists (`disable_existing_loggers`). After each run() it reports
#: its loggers and logs a line through each.
_OWN_HANDLERS_SCRIPT = """
import json, logging, logging.config, os, sys

from mushin import multirun
from mushin.workflows import MultiRunMetricsWorkflow

out = sys.argv[1]


def lib_import():
    if "task_lib" not in logging.Logger.manager.loggerDict:
        # A logger the script had already (a library it imported made it):
        # what the task adds to it is the task's.
        logging.getLogger("shared_lib").addHandler(logging.NullHandler())
        logging.config.dictConfig(
            {
                "version": 1,
                "disable_existing_loggers": False,
                "handlers": {
                    "task_lib_file": {
                        "class": "logging.FileHandler",
                        "filename": os.path.join(out, "task_lib.log"),
                    }
                },
                "loggers": {
                    "task_lib": {
                        "handlers": ["task_lib_file"],
                        "level": "INFO",
                        "propagate": False,
                    }
                },
            }
        )


class W(MultiRunMetricsWorkflow):
    @staticmethod
    def task(x, sweep):
        lib_import()
        logging.getLogger(f"late_lib_{sweep}")
        logging.getLogger("task_lib").info("the library's line")
        return dict(v=float(x))


logging.basicConfig(
    filename=os.path.join(out, "script.log"), filemode="w", level=logging.INFO
)
logging.config.dictConfig(
    {
        "version": 1,
        "disable_existing_loggers": False,
        "handlers": {
            "app": {
                "class": "logging.FileHandler",
                "filename": os.path.join(out, "app.log"),
            }
        },
        "loggers": {"my_app": {"handlers": ["app"], "level": "INFO"}},
    }
)
logging.config.dictConfig(
    {
        "version": 1,
        "disable_existing_loggers": False,
        "handlers": {"lib_console": {"class": "logging.NullHandler"}},
        "loggers": {"import_lib": {"handlers": ["lib_console"], "propagate": False}},
    }
)
logging.getLogger("shared_lib")
sub = logging.getLogger("my_project.sub")
sub.setLevel(logging.INFO)
sub.addHandler(logging.FileHandler(os.path.join(out, "sub.log")))
loggers = ("my_app", "my_project.sub", "import_lib", "task_lib", "shared_lib")


def handlers():
    found = {}
    for name in loggers:
        logger = logging.Logger.manager.loggerDict.get(name)
        if isinstance(logger, logging.Logger):
            found[name] = [h.get_name() or type(h).__name__ for h in logger.handlers]
            found[name].append(logger.disabled)
    return found


before = handlers()
ids = {name: [id(h) for h in logging.getLogger(name).handlers] for name in loggers[:3]}
launcher = json.loads(os.environ["LAUNCHER"])
sweeps = [
    [
        "+hydra.job_logging.loggers.my_project.level=INFO",
        "+hydra.job_logging.loggers.my_project.handlers=[file]",
    ],
    ["hydra/job_logging=disabled", "hydra/hydra_logging=disabled"],
    [
        "hydra.job_logging.disable_existing_loggers=true",
        "hydra.hydra_logging.disable_existing_loggers=true",
    ],
]
reports = []
for i, overrides in enumerate(sweeps):
    W().run(
        x=multirun([1, 2]),
        sweep=i,
        working_dir=os.path.join(out, f"sweep{i}"),
        overrides=overrides,
        **launcher,
    )
    reports.append(
        {
            "handlers": handlers(),
            "same": all(
                [id(h) for h in logging.getLogger(name).handlers] == ids[name]
                for name in ids
            ),
            "sub": sub.level,
            "late": {
                name: logger.disabled
                for name, logger in logging.Logger.manager.loggerDict.items()
                if name.startswith("late_lib_")
                and isinstance(logger, logging.Logger)
            },
        }
    )
    for name in loggers:
        logging.getLogger(name).info(f"the script's line after sweep {i}")
logging.shutdown()
print("REPORT:" + json.dumps({"before": before, "after": reports}))
"""


@pytest.mark.parametrize("launcher", _LAUNCHERS)
def test_a_sweep_leaves_alone_every_logger_its_config_does_not_configure(
    tmp_path, launcher
):
    """A script's handler on its own logger, made by a `dictConfig` of its
    own and then taken out of logging's tables by a library's `dictConfig`
    at import; a handler a library gives its own logger, imported before
    run() or by the task inside it, and one the task adds to a logger the
    script had; and the script's handler and level on
    `my_project.sub`, a child of a logger the sweep's config configures
    (which `dictConfig` resets): each is on its logger after each run(),
    the same object, and gets the script's lines after it, under each
    launcher; and no logger stays disabled after a sweep whose logging
    config disables every logger that exists (Hydra's `disabled` logging,
    `disable_existing_loggers`), one a library the task imports first makes
    in one of its jobs included.

    Regression: unreleased (found in review of 29dcfb5): the launch's
    handlers were known by their names, which `dictConfig` gives each, and
    taken off every logger: the script's `app` handler, which a library's
    `dictConfig` had taken out of logging's tables, and the library's own
    handler, made during the run, were taken off and closed, so their
    lines after run() were lost. Regression: unreleased (found in review
    of 93abe61): a logger first made in a job, which the next job's
    `dictConfig` disabled, stayed disabled for the rest of the process."""
    import os
    import subprocess
    import sys

    script = tmp_path / "a_script.py"
    script.write_text(_OWN_HANDLERS_SCRIPT, encoding="utf-8")
    out = tmp_path / "out"
    out.mkdir()
    done = subprocess.run(
        [sys.executable, str(script), str(out)],
        cwd=tmp_path,
        env={**os.environ, "LAUNCHER": json.dumps(launcher)},
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert done.returncode == 0, done.stderr[-3000:]
    (report,) = [
        json.loads(x[len("REPORT:") :])
        for x in done.stdout.splitlines()
        if x.startswith("REPORT:")
    ]
    import logging

    # Hydra's basic launcher, and joblib's with one job, run the jobs in the
    # script's process; joblib's with two, in others.
    in_process = launcher.get("launcher_config", {}).get("n_jobs", 1) == 1
    own = {
        "my_app": ["app", False],
        "my_project.sub": ["FileHandler", False],
        "import_lib": ["lib_console", False],
    }
    assert report["before"] == {**own, "shared_lib": [False]}
    for after in report["after"]:
        if in_process:
            assert after["handlers"] == {
                **own,
                "task_lib": ["task_lib_file", False],
                "shared_lib": ["NullHandler", False],
            }
        else:  # the library runs in the jobs' processes
            after["handlers"].pop("task_lib", None)
            assert after["handlers"] == {**own, "shared_lib": [False]}
        assert after["same"]
        assert after["sub"] == logging.INFO
        assert not any(after["late"].values()), after["late"]
    if in_process:
        assert sorted(report["after"][-1]["late"]) == [
            "late_lib_0",
            "late_lib_1",
            "late_lib_2",
        ]
    for log, name in [("app.log", "my_app"), ("sub.log", "my_project.sub")]:
        lines = (out / log).read_text(encoding="utf-8")
        for i in range(3):
            assert lines.count(f"the script's line after sweep {i}") == 1, name
    if in_process:
        lines = (out / "task_lib.log").read_text(encoding="utf-8")
        # The second and third sweeps' logging disables the library's
        # logger in their jobs, as it does every logger.
        assert lines.count("the library's line") == 2
        for i in range(3):
            assert lines.count(f"the script's line after sweep {i}") == 1


#: A script run under a locale whose encoding is not UTF-8 (ASCII, as `C`
#: gives, standing in for Windows' code page), its console in UTF-8. Its
#: task logs `é` and, unless told not to, an emoji, as Lightning's tips do.
#: It runs a sweep per case, with that case's overrides, and reports the
#: locale's encoding.
_JOB_LOG_SCRIPT = """
import json, locale, logging, os, sys

from mushin import multirun
from mushin.workflows import MultiRunMetricsWorkflow


class W(MultiRunMetricsWorkflow):
    @staticmethod
    def task(x, emoji):
        log = logging.getLogger("task")
        log.info("accent \\u00e9")
        if emoji:
            log.info("tip \\U0001f4a1")
        return dict(v=float(x))


try:
    # Hydra 1.4 builds a logging config's handler classes under the
    # caller's execution whitelist (one outside its own, unchecked, warns);
    # the launch carries it into each job.
    from hydra.utils import execution_whitelist
except ImportError:  # Hydra 1.3 has none
    import contextlib

    def execution_whitelist(*targets):
        return contextlib.nullcontext()


out = sys.argv[1]
cases = json.loads(os.environ["CASES"])
launcher = json.loads(os.environ["LAUNCHER"])
for name, (overrides, emoji) in cases.items():
    with execution_whitelist("logging.handlers.RotatingFileHandler"):
        W().run(
            x=multirun([1, 2]),
            emoji=emoji,
            working_dir=os.path.join(out, name),
            overrides=overrides,
            **launcher,
        )
print("REPORT:" + json.dumps({"locale": locale.getpreferredencoding(False)}))
"""

#: Each case's overrides, and whether its task logs the emoji.
_JOB_LOG_CASES = {
    # Hydra's default job logging: its `file` handler names no encoding.
    "default": ([], True),
    # The user's own encoding, which stays.
    "latin-1": (["+hydra.job_logging.handlers.file.encoding=latin-1"], False),
    # No file handler at all: nothing to set, and none is made.
    "no file": (
        [
            "~hydra.job_logging.handlers.file",
            "hydra.job_logging.root.handlers=[console]",
        ],
        True,
    ),
    # A rotating handler of the user's own, named otherwise.
    "rotating": (
        [
            "+hydra.job_logging.handlers.rot={class:logging.handlers.RotatingFileHandler,filename:rot.log,maxBytes:1000000}",
            "hydra.job_logging.root.handlers=[console,file,rot]",
        ],
        True,
    ),
}


@pytest.mark.parametrize("launcher", _LAUNCHERS)
def test_each_cells_job_log_is_written_in_utf8_whatever_the_locale(tmp_path, launcher):
    """Under a locale whose encoding is not UTF-8, and under each launcher,
    a task's `é` and emoji reach its cell's job log (Hydra's `file`
    handler, and a rotating handler of the user's own named otherwise),
    written in UTF-8, with no "--- Logging error ---"; a handler whose
    config names its encoding (`latin-1`) keeps it, and gets no `errors`;
    and a job logging config with no file handler is left as it is, no
    handler added to it.

    Regression: unreleased (found on Windows CI): Hydra's job log file
    handler opens its file in the locale's encoding (cp1252) with strict
    errors, so a line holding a character it lacks, such as Lightning's
    tip emoji, was dropped with a "--- Logging error ---" message."""
    import os
    import subprocess
    import sys

    import yaml

    script = tmp_path / "a_script.py"
    script.write_text(_JOB_LOG_SCRIPT, encoding="utf-8")
    out = tmp_path / "out"
    out.mkdir()
    env = {
        **{k: v for k, v in os.environ.items() if not k.startswith("LC_")},
        "LC_ALL": "C",
        "LANG": "C",
        "PYTHONUTF8": "0",
        "PYTHONIOENCODING": "utf-8",
        "CASES": json.dumps(_JOB_LOG_CASES),
        "LAUNCHER": json.dumps(launcher),
    }
    done = subprocess.run(
        [sys.executable, "-X", "utf8=0", str(script), str(out)],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=600,
    )
    assert done.returncode == 0, done.stderr[-3000:]
    (report,) = [
        json.loads(x[len("REPORT:") :])
        for x in done.stdout.splitlines()
        if x.startswith("REPORT:")
    ]
    # The case only stands where the locale's encoding lacks the emoji.
    assert report["locale"].replace("-", "").lower() != "utf8", report
    assert "Logging error" not in done.stdout + done.stderr
    for name in _JOB_LOG_CASES:
        for num in range(2):
            cell = out / name / str(num)
            hydra_cfg = yaml.safe_load(
                (cell / ".hydra" / "hydra.yaml").read_text(encoding="utf-8")
            )["hydra"]
            handlers = hydra_cfg["job_logging"]["handlers"]
            log = cell / "mushin_workflow.log"
            if name == "latin-1":
                assert handlers["file"]["encoding"] == "latin-1"
                assert "errors" not in handlers["file"]
                assert "accent \u00e9".encode("latin-1") in log.read_bytes()
            elif name == "no file":
                assert set(handlers) == {"console"}
                assert not log.exists()
                assert not any(
                    ".encoding=" in text or ".errors=" in text
                    for text in hydra_cfg["overrides"]["hydra"]
                )
            else:
                files = {"file": log, "rot": cell / "rot.log"}
                for handler in ("file", "rot") if name == "rotating" else ("file",):
                    assert handlers[handler]["encoding"] == "utf-8"
                    assert handlers[handler]["errors"] == "backslashreplace"
                    written = files[handler].read_text(encoding="utf-8")
                    assert "accent \u00e9" in written, handler
                    assert "tip \U0001f4a1" in written, handler
