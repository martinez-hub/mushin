# Copyright 2023, MASSACHUSETTS INSTITUTE OF TECHNOLOGY
# SPDX-License-Identifier: MIT
"""What 0.22 deprecates warns where it is used, says what to use instead, and
keeps working until 0.23 removes it: the detection, image quality, audio and
retrieval batteries (with their built-in tasks), the battery names on the
top-level namespace, the tuners, `RobustnessCurve`, the MCP server, `Study`,
and `mushin.llm.compare_llms` with the aliases that type its arguments.

Each warning is a DeprecationWarning attributed to the caller's own line,
which Python shows by default in a script or notebook."""

from __future__ import annotations

import inspect
import pydoc
import warnings

import pytest

REMOVAL = "will be removed in mushin 0.23"

GOING = {  # deprecated battery -> the extra it needs, which goes with it
    "detection": "detection",
    "image_quality": "image",
    "audio": "audio",
    "retrieval": None,
}
KEPT = ("classification", "segmentation", "regression")


def _ours(record) -> list[warnings.WarningMessage]:
    """The warnings in ``record`` that announce a 0.22 deprecation."""
    return [w for w in record if REMOVAL in str(w.message)]


# --- the battery names on the top-level namespace -----------------------------


@pytest.mark.parametrize("task", [*KEPT, *GOING])
def test_a_battery_name_on_mushin_still_resolves_with_a_warning(task):
    import mushin
    import mushin.benchmark

    name = f"{task}_battery"
    with pytest.warns(
        DeprecationWarning, match=rf"^mushin\.{name} is deprecated"
    ) as rec:
        value = getattr(mushin, name)
    assert value is getattr(mushin.benchmark, name)
    assert rec[0].filename == __file__
    if task in GOING:  # its new home goes too: say what to do instead
        assert f"as will mushin.benchmark.{name}" in str(rec[0].message)
        assert "mushin.benchmark.Task" in str(rec[0].message)
    else:
        assert str(rec[0].message).endswith(f"use mushin.benchmark.{name}.")
    # Not cached, so the next access warns too, and not listed, so help(),
    # dir() and a star-import never read it.
    assert name not in vars(mushin)
    with pytest.warns(DeprecationWarning, match=rf"^mushin\.{name} is deprecated"):
        getattr(mushin, name)
    assert name not in mushin.__all__
    assert name not in dir(mushin)


def test_from_mushin_import_a_battery_name_warns():
    namespace: dict = {}
    with pytest.warns(DeprecationWarning, match=r"^mushin\.regression_battery"):
        exec("from mushin import regression_battery", namespace)
    import mushin.benchmark

    assert namespace["regression_battery"] is mushin.benchmark.regression_battery


def test_reading_the_namespace_whole_says_nothing_deprecated():
    """help(mushin), inspect and a star-import read every listed name: none of
    them is a deprecated one, so none warns."""
    import mushin

    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        pydoc.render_doc(mushin)
        inspect.getmembers(mushin)
        exec("from mushin import *", {})
    assert not _ours(rec), [str(w.message) for w in _ours(rec)]


# --- the batteries mushin.benchmark deprecates ---------------------------------


@pytest.mark.parametrize("task", sorted(GOING))
def test_a_deprecated_battery_warns_when_called(task):
    from mushin import benchmark

    factory = getattr(benchmark, f"{task}_battery")
    with pytest.warns(
        DeprecationWarning, match=rf"^{task}_battery is deprecated"
    ) as rec:
        try:
            battery = factory()
        except ImportError:  # its extra is absent; the warning came first
            battery = None
    assert rec[0].filename == __file__
    message = str(rec[0].message)
    assert REMOVAL in message
    assert f"the built-in {task!r} task" in message
    extra = GOING[task]
    if extra is None:
        assert "extra" not in message
    else:
        assert f"the `{extra}` extra" in message
    assert "Bring your own torchmetrics" in message
    if battery is not None:  # still works until 0.23
        assert battery and all(hasattr(m, "update") for m in battery.values())


@pytest.mark.parametrize("task", KEPT)
def test_a_kept_battery_does_not_warn(task):
    from mushin import benchmark

    kwargs = {} if task == "regression" else {"num_classes": 3}
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        getattr(benchmark, f"{task}_battery")(**kwargs)
        benchmark.get_task(task)
    assert not _ours(rec)


@pytest.mark.parametrize("task", sorted(GOING))
def test_a_deprecated_builtin_task_warns_when_looked_up(task):
    from mushin.benchmark import get_task, list_tasks

    with pytest.warns(
        DeprecationWarning, match=rf"^task={task!r} is deprecated"
    ) as rec:
        found = get_task(task)
    assert rec[0].filename == __file__
    assert f"as will {task}_battery" in str(rec[0].message)
    assert found.description.endswith("Deprecated: removed in mushin 0.23.")
    assert list_tasks()[task] == found.description


def test_a_task_registered_under_a_deprecated_name_is_the_users_and_does_not_warn():
    from mushin.benchmark import Task, get_task, register_task

    mine = Task(
        battery=lambda num_classes=None, ignore_index=None: {},
        predict_fn=lambda model, x: (model(x), None),
        requires_num_classes=False,
    )
    register_task("audio", mine, overwrite=True)  # conftest restores the registry
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        assert get_task("audio") is mine
    assert not _ours(rec)


def test_compare_by_a_deprecated_task_name_warns_once_from_the_callers_line():
    """compare(task="retrieval") warns for the task, and its battery, built
    through the private factory, does not warn again."""
    import torch

    from mushin.benchmark import compare

    batch = (
        torch.tensor([0.9, 0.1, 0.5, 0.4]),  # each document's score
        (torch.tensor([0, 1, 1, 0]), torch.tensor([0, 0, 1, 1])),  # relevance, query
    )
    methods = {"identity": [torch.nn.Identity(), torch.nn.Identity()]}
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        result = compare(methods, [batch], task="retrieval")
    ours = _ours(rec)
    assert len(ours) == 1, [str(w.message) for w in ours]
    assert ours[0].filename == __file__
    assert str(ours[0].message).startswith("task='retrieval' is deprecated")
    assert "retrieval_map" in result.data  # and it still runs


# --- the tuners ----------------------------------------------------------------


class _Stop(Exception):
    pass


@pytest.mark.parametrize(
    "name, finder, kwargs",
    [
        ("tune_batch_size", "scale_batch_size", {"effective_batch_size": 8}),
        ("tune_learning_rate", "lr_find", {}),
    ],
)
def test_a_tuner_warns_before_it_does_anything(monkeypatch, name, finder, kwargs):
    import mushin
    from mushin import _tuning

    def stop(what):  # the tuner's first step after its warning
        raise _Stop(what)

    monkeypatch.setattr(_tuning, "require_lightning", stop)
    with pytest.warns(
        DeprecationWarning, match=rf"^mushin\.{name} is deprecated"
    ) as rec:
        with pytest.raises(_Stop):
            getattr(mushin, name)(None, None, **kwargs)
    assert rec[0].filename == __file__
    assert REMOVAL in str(rec[0].message)
    assert f"Tuner(trainer).{finder}(...)" in str(rec[0].message)
    assert name in mushin.__all__  # deprecated, not moved: still listed


# --- RobustnessCurve -------------------------------------------------------------


def test_robustness_curve_warns_when_made_and_its_replacement_does_not():
    from mushin.workflows import MultiRunMetricsWorkflow, RobustnessCurve

    class Curve(RobustnessCurve):
        @staticmethod
        def task(epsilon):
            return dict(accuracy=1 - epsilon)

    with pytest.warns(
        DeprecationWarning, match=r"^RobustnessCurve is deprecated"
    ) as rec:
        Curve()
    assert rec[0].filename == __file__
    assert REMOVAL in str(rec[0].message)

    class Replacement(MultiRunMetricsWorkflow):
        @staticmethod
        def task(epsilon):
            return dict(accuracy=1 - epsilon)

    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        Replacement()
    assert not _ours(rec)


def test_robustness_curves_migration_gives_the_same_curve(tmp_path):
    """The message's advice: a MultiRunMetricsWorkflow swept over epsilon, and
    its dataset sorted by epsilon, is the curve RobustnessCurve gave."""
    from mushin import MultiRunMetricsWorkflow, multirun
    from mushin.workflows import RobustnessCurve

    def task(epsilon):
        return dict(accuracy=1 - epsilon)

    class Old(RobustnessCurve):
        pass

    class New(MultiRunMetricsWorkflow):
        pass

    Old.task = New.task = staticmethod(task)
    with pytest.warns(DeprecationWarning):
        old = Old()
    old.run(epsilon=[0.2, 0.0, 0.1], working_dir=str(tmp_path / "old"))
    new = New()
    new.run(epsilon=multirun([0.2, 0.0, 0.1]), working_dir=str(tmp_path / "new"))
    expected = old.to_xarray()["accuracy"]
    got = new.to_xarray()["accuracy"].sortby("epsilon")
    assert list(got["epsilon"].values) == list(expected["epsilon"].values)
    assert list(got.values) == list(expected.values)


# --- the MCP server ----------------------------------------------------------------


def test_create_server_warns_and_tells_the_client(tmp_path):
    from mushin.mcp.server import create_server

    with pytest.warns(DeprecationWarning, match=r"^mushin's MCP server") as rec:
        server = create_server(root=tmp_path)
    assert rec[0].filename == __file__
    assert REMOVAL in str(rec[0].message)
    # An MCP client reads no Python warning: the server's instructions say it.
    assert "deprecated and will be removed in mushin 0.23" in server.instructions


def test_the_console_script_says_it_once_on_stderr(monkeypatch, capsys):
    """`mushin-mcp` prints one DEPRECATION line on stderr (stdout carries the
    protocol) and silences create_server's own warning."""
    from mushin.mcp import __main__ as cli
    from mushin.mcp import server

    class _Built:
        def run(self):
            pass

    def create_server(root):
        server.create_server(root=root)  # the real one, which warns
        return _Built()

    monkeypatch.setattr(cli, "create_server", create_server)
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        cli.main([])
    assert not _ours(rec), [str(w.message) for w in _ours(rec)]
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err.count("DEPRECATION: mushin's MCP server") == 1
    assert REMOVAL in captured.err


# --- Study ---------------------------------------------------------------------


def test_study_warns_once_when_made_and_says_what_to_use():
    import torch

    import mushin
    from _study_checkpoints import loader, save_models
    from mushin import Study

    def load(path):
        return torch.load(path, weights_only=False)

    with pytest.warns(DeprecationWarning, match=r"^Study is deprecated") as rec:
        Study({"m": lambda seed: "x"}, load, [0], loader(), num_classes=3)
    assert len(_ours(rec)) == 1
    assert rec[0].filename == __file__
    message = str(rec[0].message)
    assert REMOVAL in message
    assert "then call mushin.compare on the saved models" in message
    assert "mushin.compare({method: [load_fn(path), ...]}" in message
    # from_checkpoints makes its Study through the constructor: one warning,
    # from the line that called from_checkpoints.
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        Study.from_checkpoints(
            save_models(_tmp(), ["a", "b"]), load, loader(), num_classes=3
        )
    ours = _ours(rec)
    assert len(ours) == 1, [str(w.message) for w in ours]
    assert ours[0].filename == __file__
    # Deprecated, not moved: still listed, and reading the name says nothing.
    assert "Study" in mushin.__all__
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        assert mushin.Study is Study
    assert not _ours(rec)


def _tmp():
    import tempfile
    from pathlib import Path

    return Path(tempfile.mkdtemp())


def test_compare_on_the_loaded_checkpoints_is_what_from_checkpoints_gave(tmp_path):
    """The message's advice for checkpoints already trained: compare on the
    loaded models gives the result Study.from_checkpoints(...).run() gave."""
    import pandas as pd
    import torch
    import xarray as xr

    from _study_checkpoints import loader, save_models
    from mushin import Study
    from mushin.benchmark import compare

    def load(path):
        return torch.load(path, weights_only=False)

    checkpoints = save_models(tmp_path, ["a", "b"], n_seeds=3)
    with pytest.warns(DeprecationWarning):
        old = Study.from_checkpoints(checkpoints, load, loader(), num_classes=3)
    expected = old.run()
    got = compare(
        {m: [load(p) for p in paths] for m, paths in checkpoints.items()},
        loader(),
        num_classes=3,
    )
    xr.testing.assert_equal(got.data, expected.data)
    pd.testing.assert_frame_equal(got.comparisons, expected.comparisons)


# --- compare_llms and its argument types -----------------------------------------


def _systems():
    """Two fake systems whose scores vary by seed, so both axes have a
    sampling distribution to compare."""
    import random

    def careful(inputs, seed):
        rng = random.Random(seed)
        return [str(x if rng.random() < 0.9 else -1) for x in inputs]

    def sloppy(inputs, seed):
        rng = random.Random(1000 + seed)
        return [str(x if rng.random() < 0.6 else -1) for x in inputs]

    return {"careful": careful, "sloppy": sloppy}


def _exact(output, reference):
    return float(output == reference)


def _near(output, reference):
    """A fractional score, so a run's mean is not exact in floating point."""
    return 1 / (1 + abs(int(output) - int(reference)))


def test_compare_llms_warns_on_every_call_from_the_callers_line():
    from mushin import llm

    data = [{"input": i, "reference": str(i)} for i in range(6)]
    for _ in range(2):  # every call: no once-per-process registry hides one
        with warnings.catch_warnings(record=True) as rec:
            warnings.simplefilter("always")
            llm.compare_llms(_systems(), data, _exact, seeds=[0, 1, 2])
        ours = _ours(rec)
        assert len(ours) == 1, [str(w.message) for w in ours]
        assert ours[0].category is DeprecationWarning
        assert ours[0].filename == __file__
        message = str(ours[0].message)
        assert message.startswith("mushin.llm.compare_llms is deprecated")
        assert "mushin.llm.compare_scores" in message
    # Deprecated, not moved: still listed. What stays says nothing.
    assert "compare_llms" in llm.__all__
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        llm.compare_scores({"a": [1.0, 0.0, 1.0], "b": [0.0, 0.0, 1.0]})
        judge = llm.llm_judge(lambda prompt, seed: "Score: 0.75", "Rate 0-1.")
        assert judge("an answer", "a reference") == 0.75
    assert not _ours(rec)


def test_compare_llms_warns_before_it_checks_or_calls_anything():
    """The warning comes first, so a call that fails still says it."""
    from mushin.llm import compare_llms

    with pytest.warns(DeprecationWarning, match=r"^mushin\.llm\.compare_llms"):
        with pytest.raises(ValueError, match="`systems` is empty"):
            compare_llms({}, [], _exact)


def test_compare_scores_over_the_same_items_is_what_compare_llms_gave():
    """The message's advice: score each item, and compare_scores over the
    (seed, item) scores gives the comparison compare_llms gave, on both axes,
    once its seed axis is labelled with the seeds (it numbers them 0, 1, ...)
    and up to rounding in the means (np.mean sums pairwise, compare_llms
    summed in order). Seeds other than 0..n-1 and fractional scores, so
    neither difference can pass unseen."""
    import pandas as pd
    import xarray as xr

    from mushin.llm import compare_llms, compare_scores

    data = [{"input": i, "reference": str(i)} for i in range(24)]
    seeds = [3, 7, 11, 19]
    with pytest.warns(DeprecationWarning):
        old = compare_llms(_systems(), data, _near, seeds=seeds, test="welch")
    inputs = [ex["input"] for ex in data]
    refs = [ex["reference"] for ex in data]
    scores = {
        name: [
            [_near(o, r) for o, r in zip(system(inputs, seed), refs, strict=True)]
            for seed in seeds
        ]
        for name, system in _systems().items()
    }
    new = compare_scores(scores, test="welch")
    # A real comparison on both axes, not a masked or degenerate one.
    assert not old.comparisons[["p_value", "item_p"]].isna().any().any()
    assert list(new.data["seed"].values) == [0, 1, 2, 3]
    new.data = new.data.assign_coords(seed=seeds)
    pd.testing.assert_frame_equal(
        new.comparisons, old.comparisons, check_exact=False, rtol=1e-12
    )
    xr.testing.assert_allclose(new.data, old.data, rtol=1e-12)


@pytest.mark.parametrize("name", ["System", "Metric", "Example"])
def test_an_alias_compare_llms_takes_warns_on_every_read(name):
    import mushin.llm
    from mushin.llm import _types

    for _ in range(2):  # not cached, so the next read warns too
        with pytest.warns(
            DeprecationWarning, match=rf"^mushin\.llm\.{name} is deprecated"
        ) as rec:
            value = getattr(mushin.llm, name)
        assert rec[0].filename == __file__
        assert REMOVAL in str(rec[0].message)
        assert value is getattr(_types, name)
    assert name not in vars(mushin.llm)
    assert name not in mushin.llm.__all__
    assert name not in dir(mushin.llm)
    namespace: dict = {}
    with pytest.warns(DeprecationWarning, match=rf"^mushin\.llm\.{name}"):
        exec(f"from mushin.llm import {name}", namespace)
    assert namespace[name] is getattr(_types, name)


def test_an_unknown_name_on_mushin_llm_is_still_an_attribute_error():
    import mushin.llm

    with pytest.raises(AttributeError, match="has no attribute 'Systems'"):
        mushin.llm.Systems  # noqa: B018 - the read is the test
    assert not hasattr(mushin.llm, "Systems")


def test_reading_mushin_llm_whole_says_nothing_deprecated():
    """help(mushin.llm), inspect and a star-import read every listed name:
    none of them is a deprecated alias, and compare_llms warns only when
    called."""
    import mushin.llm

    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        pydoc.render_doc(mushin.llm)
        inspect.getmembers(mushin.llm)
        exec("from mushin.llm import *", {})
    assert not _ours(rec), [str(w.message) for w in _ours(rec)]
