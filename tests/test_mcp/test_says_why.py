# Copyright 2023, MASSACHUSETTS INSTITUTE OF TECHNOLOGY
# SPDX-License-Identifier: MIT
"""The MCP server says why it serves a run without one of its files, or
answers a call with an error: a file a symlink leads out of ``--root`` is
named with that reason wherever an unreadable one would be, and a tool's
error reaches the client with its text."""

from __future__ import annotations

import json
import shutil
import warnings
from pathlib import Path

import pytest

import mushin
from mushin._resume import STATUS_FILE
from mushin._sweep_io import ERROR_FILE, MANIFEST_FILE, METRICS_FILE
from mushin.mcp.server import (
    _OUTSIDE_ROOT,
    _describe_experiment,
    _get_config,
    _get_failures,
    _get_metrics,
    _get_provenance,
)
from mushin.workflows import MultiRunMetricsWorkflow


class _FailsAt2(MultiRunMetricsWorkflow):
    @staticmethod
    def task(x):
        if x == 2:
            raise RuntimeError("boom")
        return dict(score=float(x))


def _sweep(root: Path) -> Path:
    """A sweep under ``root``: x=1, 2 (failed), 3, in dirs 0, 1, 2."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _FailsAt2().run(
            x=mushin.multirun([1, 2, 3]),
            working_dir=str(root / "s"),
            on_error="nan",
        )
    return root / "s"


def _lead_out(file: Path, outside: Path) -> None:
    """Move ``file`` out of the root, unchanged, and leave a symlink to it."""
    outside.mkdir(exist_ok=True)
    moved = outside / f"{file.parent.name}-{file.name}"
    shutil.move(file, moved)
    file.symlink_to(moved)


@pytest.fixture
def sweep(tmp_path):
    root, outside = tmp_path / "root", tmp_path / "outside"
    return _sweep(root), root, outside


def test_a_config_out_of_root_is_null_with_why(sweep):
    """Regression: the config was null with no `config_error`, and
    `describe_experiment` had no `unreadable`."""
    s, root, outside = sweep
    _lead_out(s / "2" / ".hydra" / "config.yaml", outside)
    one = _get_config(s, job=2, root=root)
    assert one["config"] is None
    assert one["config_error"] == _OUTSIDE_ROOT
    assert _get_config(s, root=root)["config_errors"] == {"2": _OUTSIDE_ROOT}
    unreadable = _describe_experiment(s, root=root)["unreadable"]
    assert unreadable == {"2": {".hydra/config.yaml": _OUTSIDE_ROOT}}
    # Without a root the same file is read: it is the symlink that is refused.
    assert _get_config(s, job=2)["config"] == {"x": 3}


def test_a_metrics_file_out_of_root_is_listed_unreadable(sweep):
    """Regression: the run's metrics were `{}` with no `unreadable` entry,
    and `reduced` averaged the other runs as if that were all of them."""
    s, root, outside = sweep
    _lead_out(s / "0" / METRICS_FILE, outside)
    out = _get_metrics(s, reduce="mean", root=root)
    assert out["per_run"][0] == {}
    assert out["unreadable"] == {"0": {METRICS_FILE: _OUTSIDE_ROOT}}
    assert _get_metrics(s)["per_run"][0] == {"mushin_metrics": {"score": 1.0}}


@pytest.mark.parametrize(
    "escaping, named",
    [
        (STATUS_FILE, STATUS_FILE),
        (".hydra/hydra.yaml", ".hydra/hydra.yaml"),
    ],
)
def test_metrics_vouched_for_out_of_root_say_which_file_led_out(sweep, escaping, named):
    """The record and snapshot that say whose a run's metrics are must be
    read within the root (#409); one that is not leaves the metrics unserved,
    and now says so."""
    s, root, outside = sweep
    _lead_out(s / "2" / escaping, outside)
    out = _get_metrics(s, root=root)
    assert out["per_run"][2] == {}
    assert out["unreadable"] == {
        "2": {
            METRICS_FILE: (
                f"{named} is reached through a symlink out of the server's root "
                "(--root), so not read: it says whose these metrics are, so they "
                "are not served"
            )
        }
    }


def test_a_provenance_record_out_of_root_is_listed_unreadable(sweep):
    """Regression: `num_runs` dropped by one, and nothing said why."""
    s, root, outside = sweep
    records = sorted(s.glob("**/mushin_provenance.json"))
    assert records, "the sweep records provenance"
    where = str(records[0].parent.relative_to(s))
    _lead_out(records[0], outside)
    out = _get_provenance(s, root=root)
    assert where not in out["runs"]
    assert out["unreadable"] == {where: _OUTSIDE_ROOT}


def test_a_traceback_out_of_root_says_so(sweep):
    """Regression: the failure had neither `traceback` nor
    `traceback_error`."""
    s, root, outside = sweep
    _lead_out(s / "1" / ERROR_FILE, outside)
    (failure,) = _get_failures(s, root=root)["failures"]
    assert failure["combo"] == "x=2"
    assert "traceback" not in failure
    assert failure["traceback_error"] == _OUTSIDE_ROOT
    (failure,) = _get_failures(s)["failures"]
    assert "boom" in failure["traceback"]


def test_a_cell_whose_files_lead_out_of_root_is_named_unjudged(sweep):
    """`mushin.show` reads a metrics file the server must not: when it is
    not the one the cell's record wrote, show lists the cell failed. The
    server cannot tell, and says which cell it did not judge, and why.

    Regression: `get_failures` gave `count: 0` and nothing more."""
    s, root, outside = sweep
    metrics = s / "0" / METRICS_FILE
    _lead_out(metrics, outside)
    metrics.resolve().write_text(json.dumps({"score": 99.0}), encoding="utf-8")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        shown = {r["x"]: r["status"] for r in mushin.show(s).rows}
    assert shown[1] == "failed"
    out = _get_failures(s, root=root)
    assert [f["combo"] for f in out["failures"]] == ["x=2"]
    assert out["unreadable"] == {
        "0": (
            f"{METRICS_FILE} is reached through a symlink out of the server's "
            "root (--root), so not read: whether its cell failed is not known"
        )
    }


def test_a_manifest_out_of_root_is_listed_unreadable(sweep):
    s, root, outside = sweep
    _lead_out(s / MANIFEST_FILE, outside)
    out = _get_failures(s, root=root)
    assert out["unreadable"] == {MANIFEST_FILE: _OUTSIDE_ROOT}
    (failure,) = out["failures"]
    assert failure["combo"] == "x=2"
    assert failure["error"] is None  # the manifest's, which was not read


def test_a_whole_sweep_in_root_names_nothing_unreadable(sweep):
    s, root, _ = sweep
    for out in (
        _describe_experiment(s, root=root),
        _get_metrics(s, root=root),
        _get_failures(s, root=root),
        _get_provenance(s, root=root),
    ):
        assert "unreadable" not in out


def _call(server, name, arguments):
    import anyio
    from mcp import Client

    async def scenario():
        async with Client(server, raise_exceptions=True) as client:
            return await client.call_tool(name, arguments)

    return anyio.run(scenario)


@pytest.mark.parametrize(
    "name, arguments, says",
    [
        ("get_config", {"path": "../elsewhere"}, "RootError: "),
        ("describe_experiment", {"path": "/"}, "is outside the configured root"),
        ("get_metrics", {"path": "missing"}, "FileNotFoundError: "),
        ("get_failures", {"path": "missing"}, "not found"),
        ("get_config", {"path": "s", "job": 99}, "job 99 out of range"),
        ("get_metrics", {"path": "s", "reduce": "median"}, "unknown reduce"),
        ("read_dataset", {"path": "s/multirun.yaml"}, "ValueError: "),
        ("list_experiments", {"root_dir": "missing"}, "not found"),
        ("get_provenance", {"path": "missing"}, "not found"),
    ],
)
def test_a_tool_error_reaches_the_client_with_why(sweep, name, arguments, says):
    """Regression: on mcp 2.3 every such error reached the client as only
    ``Error executing tool <name>``: a typo and a root refusal read alike."""
    import mcp  # noqa: F401 - declared: must import, not skip

    from mushin.mcp.server import create_server

    s, root, _ = sweep
    result = _call(create_server(root=root), name, arguments)
    assert result.is_error is True
    (content,) = result.content
    assert says in content.text


def test_the_tools_take_the_arguments_their_functions_do():
    """The SDK reads each tool's schema through the wrapper that turns its
    errors into the SDK's ``ToolError``: every parameter is still there."""
    import anyio
    import mcp  # noqa: F401 - declared: must import, not skip
    from mcp import Client

    from mushin.mcp.server import create_server

    async def scenario():
        async with Client(create_server(root=None), raise_exceptions=True) as c:
            return await c.list_tools()

    schemas = {t.name: t.input_schema for t in anyio.run(scenario).tools}
    assert {name: sorted(s["properties"]) for name, s in schemas.items()} == {
        "list_experiments": ["root_dir"],
        "describe_experiment": ["path"],
        "get_metrics": ["metrics", "path", "reduce"],
        "get_config": ["job", "path"],
        "read_dataset": ["path"],
        "get_failures": ["path"],
        "get_provenance": ["include_config", "path"],
    }
    assert {name: s.get("required", []) for name, s in schemas.items()} == {
        "list_experiments": [],
        "describe_experiment": ["path"],
        "get_metrics": ["path"],
        "get_config": ["path"],
        "read_dataset": ["path"],
        "get_failures": ["path"],
        "get_provenance": ["path"],
    }
