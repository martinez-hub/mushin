# SPDX-License-Identifier: MIT
from pathlib import Path

import numpy as np
import pytest
import torch
from hypothesis import example, given
from hypothesis import strategies as st
from omegaconf import OmegaConf

import mushin
from mushin import multirun
from mushin._hydra import omegaconf_yaml_loader_factory
from mushin.mcp.server import RootError, _resolve, _to_jsonable
from mushin.workflows import MultiRunMetricsWorkflow


def test_to_jsonable_scalar_tensor():
    assert _to_jsonable(torch.tensor(0.5)) == 0.5


def test_to_jsonable_tensor_array():
    assert _to_jsonable(torch.tensor([1.0, 2.0])) == [1.0, 2.0]


def test_to_jsonable_numpy_and_nested():
    out = _to_jsonable({"a": np.float32(1.5), "b": [np.int64(2)]})
    assert out == {"a": 1.5, "b": [2]}


def test_to_jsonable_omegaconf():
    cfg = OmegaConf.create({"lr": 0.1, "nested": {"seed": 0}})
    assert _to_jsonable(cfg) == {"lr": 0.1, "nested": {"seed": 0}}


def test_to_jsonable_non_finite_float_becomes_string():
    assert _to_jsonable(float("inf")) == "inf"


def test_resolve_no_root_returns_absolute(tmp_path):
    target = tmp_path / "exp"
    target.mkdir()
    assert _resolve(target, None) == target.resolve()


def test_resolve_inside_root_ok(tmp_path):
    root = tmp_path
    target = tmp_path / "exp"
    target.mkdir()
    assert _resolve(target, root) == target.resolve()


def test_resolve_outside_root_raises(tmp_path):
    root = tmp_path / "allowed"
    root.mkdir()
    outside = tmp_path / "other"
    outside.mkdir()
    with pytest.raises(RootError):
        _resolve(outside, root)


def test_resolve_relative_path_under_root(tmp_path, monkeypatch):
    """A relative path with a configured root resolves under root, not the CWD."""
    root = tmp_path / "outputs"
    (root / "exp").mkdir(parents=True)
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)  # server launched from a different directory
    assert _resolve("exp", root) == (root / "exp").resolve()


def _make_jobs(base: Path, n: int) -> Path:
    """Build ``n`` Hydra job dirs named 0..n-1, each with config lr=float(i)."""
    for i in range(n):
        run = base / str(i)
        (run / ".hydra").mkdir(parents=True)
        OmegaConf.save(
            OmegaConf.create({"lr": float(i)}), run / ".hydra" / "config.yaml"
        )
    return base


def _make_experiment(base: Path, lrs=(0.1, 0.2)) -> Path:
    """Build a minimal 2-run Hydra multirun layout under ``base``."""
    for i, lr in enumerate(lrs):
        run = base / str(i)
        (run / ".hydra").mkdir(parents=True)
        OmegaConf.save(
            OmegaConf.create({"lr": lr, "seed": 0}),
            run / ".hydra" / "config.yaml",
        )
        torch.save({"accuracy": 0.8 + 0.1 * i}, run / "metrics.pt")
    return base


def test_list_experiments_finds_runs(tmp_path):
    from mushin.mcp.server import _list_experiments

    base = _make_experiment(tmp_path / "exp")
    out = _list_experiments(base)
    assert out["count"] == 2
    assert sorted(Path(r).name for r in out["runs"]) == ["0", "1"]


def test_describe_experiment_reports_sweep(tmp_path):
    from mushin.mcp.server import _describe_experiment

    base = _make_experiment(tmp_path / "exp")
    out = _describe_experiment(base)
    assert out["num_runs"] == 2
    assert "metrics.accuracy" in out["metric_keys"]
    assert out["swept_params"]["lr"] == [0.1, 0.2]
    assert "seed" not in out["swept_params"]  # constant across runs


def test_describe_experiment_reads_a_list_rooted_config(tmp_path):
    """A run whose config.yaml is a YAML list (not a mapping) flattens to one
    value under the key "" instead of failing the whole describe."""
    from mushin.mcp.server import _describe_experiment

    base = _make_experiment(tmp_path / "exp")
    OmegaConf.save(OmegaConf.create([1, 2]), base / "0" / ".hydra" / "config.yaml")
    out = _describe_experiment(base)
    assert out["num_runs"] == 2
    assert out["swept_params"][""] == [[1, 2], None]


def test_get_metrics_per_run_and_reduce(tmp_path):
    from mushin.mcp.server import _get_metrics

    base = _make_experiment(tmp_path / "exp")
    out = _get_metrics(base, reduce="mean")
    assert out["num_runs"] == 2
    # metrics saved as metrics.pt -> {"metrics": {"accuracy": ...}}
    assert out["per_run"][0]["metrics"]["accuracy"] == pytest.approx(0.8, abs=1e-5)
    assert out["reduced"]["metrics.accuracy"] == pytest.approx(0.85, abs=1e-5)


def test_get_metrics_filter(tmp_path):
    from mushin.mcp.server import _get_metrics

    base = _make_experiment(tmp_path / "exp")
    out = _get_metrics(base, metrics=["does-not-exist"])
    assert out["per_run"][0] == {}


def test_get_config_returns_configs(tmp_path):
    from mushin.mcp.server import _get_config

    base = _make_experiment(tmp_path / "exp")
    out = _get_config(base)
    assert [c["lr"] for c in out["configs"]] == [0.1, 0.2]


def test_get_config_single_job(tmp_path):
    from mushin.mcp.server import _get_config

    base = _make_experiment(tmp_path / "exp")
    out = _get_config(base, job=1)
    assert out["config"]["lr"] == 0.2


def test_read_dataset_summarizes(tmp_path):
    import xarray as xr

    from mushin.mcp.server import _read_dataset

    ds = xr.Dataset(
        {"accuracy": ("lr", [0.8, 0.9])},
        coords={"lr": [0.1, 0.2]},
    )
    nc = tmp_path / "result.nc"
    ds.to_netcdf(nc, engine="scipy")

    out = _read_dataset(nc)
    assert out["dims"] == {"lr": 2}
    assert out["coords"]["lr"] == [0.1, 0.2]
    assert out["data_vars"]["accuracy"]["max"] == pytest.approx(0.9)


def test_describe_outside_root_raises(tmp_path):
    from mushin.mcp.server import RootError, _describe_experiment

    _make_experiment(tmp_path / "allowed" / "exp")
    with pytest.raises(RootError):
        _describe_experiment(tmp_path / "elsewhere", root=tmp_path / "allowed")


def test_create_server_registers_tools():
    import mcp  # noqa: F401 - the optional `mcp` extra

    from mushin.mcp.server import create_server

    server = create_server(root=None)
    assert server.name == "mushin"


def test_server_end_to_end_in_memory(tmp_path):
    """Exercise the server over the real MCP protocol via an in-memory client."""
    import json

    import anyio  # a dependency of mcp
    import mcp  # noqa: F401 - declared: must import, not skip
    from mcp import Client

    from mushin.mcp.server import create_server

    (tmp_path / "run0" / ".hydra").mkdir(parents=True)
    server = create_server(root=tmp_path)

    async def scenario():
        async with Client(server, raise_exceptions=True) as client:
            tools = await client.list_tools()
            ok = await client.call_tool("list_experiments", {})
            bad = await client.call_tool("get_config", {"path": "../outside"})
            return {t.name for t in tools.tools}, ok, bad

    names, ok, bad = anyio.run(scenario)
    assert names == {
        "list_experiments",
        "describe_experiment",
        "get_metrics",
        "get_config",
        "read_dataset",
        "get_failures",
        "get_provenance",
    }
    assert ok.is_error is False
    payload = json.loads(ok.content[0].text)
    assert payload["count"] == 1
    assert payload["runs"] == [str(tmp_path / "run0")]
    # root containment must hold across the protocol boundary, as a tool
    # error rather than a crashed server
    assert bad.is_error is True


def test_server_serves_the_guide_as_prompt_and_resource(tmp_path):
    """An MCP client gets the agent guide, matching the installed mushin,
    without leaving the client: as the `guide` prompt (a slash command in
    Claude Code) and as the `mushin://guide` resource."""
    import anyio
    import mcp  # noqa: F401 - declared: must import, not skip
    from mcp import Client

    from mushin.__main__ import guide_text
    from mushin.mcp.server import create_server

    server = create_server(root=tmp_path)
    assert "guide" in server.instructions
    assert "read-only" in server.instructions.lower()

    async def scenario():
        async with Client(server, raise_exceptions=True) as client:
            prompts = await client.list_prompts()
            prompt = await client.get_prompt("guide")
            resources = await client.list_resources()
            resource = await client.read_resource("mushin://guide")
            return prompts, prompt, resources, resource

    prompts, prompt, resources, resource = anyio.run(scenario)
    assert [p.name for p in prompts.prompts] == ["guide"]
    assert [m.content.text for m in prompt.messages] == [guide_text()]
    assert [(str(r.uri), r.mime_type) for r in resources.resources] == [
        ("mushin://guide", "text/markdown")
    ]
    assert [c.text for c in resource.contents] == [guide_text()]
    # tests/test_docs_claims.py checks that the docs name them so.


def test_main_builds_server_without_running(monkeypatch):
    import mcp  # noqa: F401 - declared: must import, not skip

    import mushin.mcp.__main__ as cli

    captured = {}

    class _FakeServer:
        def run(self):
            captured["ran"] = True

    monkeypatch.setattr(cli, "create_server", lambda root: _FakeServer())
    cli.main(["--root", "."])
    assert captured["ran"] is True


# Fix A tests
def test_list_experiments_outside_root_raises(tmp_path):
    from mushin.mcp.server import RootError, _list_experiments

    _make_experiment(tmp_path / "allowed" / "exp")
    with pytest.raises(RootError):
        _list_experiments(tmp_path / "elsewhere", root=tmp_path / "allowed")


def test_list_experiments_defaults_base_to_root(tmp_path):
    from mushin.mcp.server import _list_experiments

    _make_experiment(tmp_path / "exp")
    out = _list_experiments(None, root=tmp_path)
    assert out["count"] == 2


# Fix B test
def test_describe_missing_experiment_raises(tmp_path):
    from mushin.mcp.server import _describe_experiment

    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(FileNotFoundError):
        _describe_experiment(empty)


# Fix C test
def test_get_config_job_out_of_range_raises(tmp_path):
    from mushin.mcp.server import _get_config

    base = _make_experiment(tmp_path / "exp")
    with pytest.raises(ValueError):
        _get_config(base, job=5)


# Fix D tests
def test_get_metrics_reduce_std(tmp_path):
    from mushin.mcp.server import _get_metrics

    base = _make_experiment(tmp_path / "exp")
    out = _get_metrics(base, reduce="std")
    # population std of [0.8, 0.9]
    assert out["reduced"]["metrics.accuracy"] == pytest.approx(0.05, abs=1e-4)


def test_get_config_single_run(tmp_path):
    from mushin.mcp.server import _get_config

    base = _make_experiment(tmp_path / "exp", lrs=(0.3,))
    out = _get_config(base)
    assert out["config"]["lr"] == 0.3
    assert "configs" not in out


def test_weights_only_used_only_when_safe(tmp_path, monkeypatch):
    """torch.load(weights_only) is used only on torch >= 2.6 (CVE-2025-32434)."""
    from mushin.mcp import server

    base = _make_experiment(tmp_path / "exp")
    seen = []
    real_load = torch.load

    def spy(*args, **kwargs):
        seen.append(kwargs.get("weights_only"))
        return real_load(*args, **kwargs)

    monkeypatch.setattr(torch, "load", spy)
    server._get_metrics(base)
    if server._torch_weights_only_safe():
        assert seen and all(w is True for w in seen)  # only ever weights_only=True
    else:
        assert seen == []  # never invoke torch.load on CVE-affected torch


def test_unreadable_metrics_skipped(tmp_path):
    from mushin.mcp.server import _get_metrics

    base = _make_experiment(tmp_path / "exp")
    (base / "0" / "bad_metrics.pt").write_bytes(b"not a real torch file")
    out = _get_metrics(base)  # must not raise
    assert "metrics" in out["per_run"][0]  # good file still loaded
    assert (
        "bad_metrics" not in out["per_run"][0]
    )  # unreadable file skipped, not executed


def test_get_metrics_filter_by_leaf(tmp_path):
    from mushin.mcp.server import _get_metrics

    base = _make_experiment(tmp_path / "exp")
    out = _get_metrics(base, metrics=["accuracy"])
    assert out["per_run"][0] == {"metrics.accuracy": pytest.approx(0.8, abs=1e-5)}


def test_metrics_defaultdict_loaded(tmp_path):
    """MetricsCallback saves defaultdict(list); the safe loader must read it."""
    import collections

    from mushin.mcp.server import _get_metrics

    base = tmp_path / "exp" / "0"
    (base / ".hydra").mkdir(parents=True)
    OmegaConf.save(OmegaConf.create({"lr": 0.1}), base / ".hydra" / "config.yaml")
    metrics = collections.defaultdict(list)
    metrics["accuracy"] = [0.8, 0.9]
    metrics["per_class"] = [np.array([0.1, 0.2])]
    torch.save(metrics, base / "fit_metrics.pt")

    out = _get_metrics(tmp_path / "exp")
    assert out["per_run"][0]["fit_metrics"]["accuracy"] == [0.8, 0.9]


def test_malicious_metrics_not_executed(tmp_path):
    """A metrics file whose unpickling would run code must be skipped, not run."""
    import os

    from mushin.mcp.server import _get_metrics

    marker = tmp_path / "pwned"

    class _Evil:
        def __reduce__(self):
            return (os.system, (f"touch {marker}",))

    base = tmp_path / "exp" / "0"
    (base / ".hydra").mkdir(parents=True)
    OmegaConf.save(OmegaConf.create({"lr": 0.1}), base / ".hydra" / "config.yaml")
    torch.save({"accuracy": 0.8}, base / "metrics.pt")  # good file
    torch.save({"x": _Evil()}, base / "evil_metrics.pt")  # malicious file

    out = _get_metrics(tmp_path / "exp")  # must not raise, must not execute
    assert not marker.exists()  # code never ran
    assert "metrics" in out["per_run"][0]  # good file still loaded
    assert "evil_metrics" not in out["per_run"][0]  # malicious file skipped


def test_ddp_config_loaded(tmp_path):
    """A run with both .hydra and .pl_hydra_rank_* configs must load .hydra one."""
    from mushin.mcp.server import _get_config

    base = tmp_path / "exp" / "0"
    (base / ".hydra").mkdir(parents=True)
    (base / ".pl_hydra_rank_1").mkdir(parents=True)
    OmegaConf.save(OmegaConf.create({"lr": 0.1}), base / ".hydra" / "config.yaml")
    OmegaConf.save(
        OmegaConf.create({"pl_testing": True}),
        base / ".pl_hydra_rank_1" / "config.yaml",
    )

    out = _get_config(tmp_path / "exp")
    assert out["config"]["lr"] == 0.1  # not None, and the .hydra config


def test_job_dirs_sorted_numerically(tmp_path):
    from mushin.mcp.server import _get_config

    base = _make_jobs(tmp_path / "exp", 11)  # jobs 0..10
    assert _get_config(base, job=10)["config"]["lr"] == 10.0
    assert _get_config(base, job=2)["config"]["lr"] == 2.0


def test_metric_symlink_outside_root_skipped(tmp_path):
    from mushin.mcp.server import _get_metrics

    root = tmp_path / "allowed"
    exp = root / "exp" / "0"
    (exp / ".hydra").mkdir(parents=True)
    OmegaConf.save(OmegaConf.create({"lr": 0.1}), exp / ".hydra" / "config.yaml")
    torch.save({"accuracy": 0.8}, exp / "metrics.pt")  # in-root
    secret = tmp_path / "outside.pt"
    torch.save({"secret": torch.tensor(42.0)}, secret)
    (exp / "leak_metrics.pt").symlink_to(secret)  # symlink escaping root

    out = _get_metrics(root / "exp", root=root)
    assert "metrics" in out["per_run"][0]  # in-root metric still read
    assert "leak_metrics" not in out["per_run"][0]  # escaping symlink refused
    # ... and named, with why, rather than read as a file the run lacks
    assert out["unreadable"]["0"]["leak_metrics.pt"] == (
        "a symlink leads it out of the server's root (--root), so it is not read"
    )


def test_get_failures_reads_no_cell_a_symlink_leads_out_of_root(tmp_path):
    """A failed cell's record outside --root, reached through a symlinked
    dir or a symlinked record, is not read: its combo is not served."""
    from mushin._resume import STATUS_FILE, write_cell_status
    from mushin.mcp.server import _get_failures

    root = tmp_path / "allowed"
    exp = root / "exp"
    outside = tmp_path / "outside"
    for name in ("0", "1"):
        write_cell_status(
            outside / name, status="failed", combo={"secret": name}, attempt=1
        )
    write_cell_status(exp / "2", status="failed", combo={"x": 2}, attempt=1)
    (exp / "0").symlink_to(outside / "0", target_is_directory=True)
    (exp / "1").mkdir()
    (exp / "1" / STATUS_FILE).symlink_to(outside / "1" / STATUS_FILE)

    assert sorted(f["combo"] for f in _get_failures(exp)["failures"]) == [
        "secret=0",
        "secret=1",
        "x=2",
    ]
    assert [f["combo"] for f in _get_failures(exp, root)["failures"]] == ["x=2"]


def _sweep_out_of_root(tmp_path, xs, fail=None):
    """A sweep ``<tmp>/allowed/s`` over ``x`` (the cell ``x=fail`` failing),
    with a dir ``<tmp>/outside`` beside --root (``<tmp>/allowed``), and its
    manifest as written."""
    import json

    class W(MultiRunMetricsWorkflow):
        @staticmethod
        def task(x):
            if x == fail:
                raise RuntimeError("boom")
            return dict(v=float(x))

    root, outside = tmp_path / "allowed", tmp_path / "outside"
    outside.mkdir()
    wd = root / "s"
    W().run(x=multirun(xs), working_dir=str(wd), on_error="nan")
    manifest = json.loads((wd / "mushin_sweep_manifest.json").read_text())
    return root, outside, wd, manifest


def _lead_out(link: Path, target: Path, text: str) -> None:
    """``link`` replaced by a symlink to ``target``, which holds ``text``."""
    target.write_text(text)
    link.unlink(missing_ok=True)
    link.symlink_to(target)


@pytest.mark.parametrize("file", ["multirun.yaml", "mushin_sweep_manifest.json"])
def test_get_failures_reads_no_sweep_file_a_symlink_leads_out_of_root(tmp_path, file):
    """The sweep's multirun.yaml names its latest run, and, without one, its
    manifest lists its dirs: either one a symlink leads out of --root is not
    read, so what the file there holds does not decide what is served, and
    the result names it.

    Regression: found in an audit of the MCP server. It read both, so an
    outside multirun.yaml naming another run, or an outside manifest listing
    the failed cell in another dir, served no failure, while ``unreadable``
    said the manifest was not read."""
    import json

    from mushin.mcp.server import _OUTSIDE_ROOT, _get_failures

    root, outside, wd, manifest = _sweep_out_of_root(tmp_path, [0, 1, 2], fail=1)
    if file == "multirun.yaml":
        text = (wd / file).read_text().replace(manifest["run_id"], "another-run")
    else:
        (wd / "multirun.yaml").unlink()  # a sweep from before runs were named
        manifest["cells"]["x=1"]["dir"] = "9"
        text = json.dumps(manifest)
    _lead_out(wd / file, outside / file, text)

    out = _get_failures(wd, root)
    assert [f["combo"] for f in out["failures"]] == ["x=1"]
    assert out["unreadable"] == {file: _OUTSIDE_ROOT}


def test_a_manifest_out_of_root_does_not_choose_a_copied_cells_dir(tmp_path):
    """Where two dirs hold one cell (a copy of a cell dir), the manifest
    names the one read; one a symlink leads out of --root is not read, so it
    does not choose which dir is served.

    Regression: found in an audit of the MCP server, which read it for
    `get_metrics`, `describe_experiment` and `get_config`."""
    import json
    import shutil

    from mushin.mcp.server import _load_runs

    root, outside, wd, manifest = _sweep_out_of_root(tmp_path, [0, 1])
    shutil.copytree(wd / "0", wd / "7")  # the same record, and its time
    manifest["cells"]["x=0"]["dir"] = "7"
    _lead_out(
        wd / "mushin_sweep_manifest.json",
        outside / "manifest.json",
        json.dumps(manifest),
    )
    with pytest.warns(UserWarning, match="more than one dir"):
        served = {Path(run.working_dir).name for run in _load_runs(wd, root)}
    assert served == {"0", "1"}  # by its record, as without a manifest


def test_tensor_metrics_skipped_on_unsafe_torch(tmp_path):
    """A raw-tensor metrics file is skipped (never unsafely loaded) on old torch."""
    from mushin.mcp import server

    base = tmp_path / "exp" / "0"
    (base / ".hydra").mkdir(parents=True)
    OmegaConf.save(OmegaConf.create({"lr": 0.1}), base / ".hydra" / "config.yaml")
    torch.save({"w": torch.tensor([1.0, 2.0])}, base / "tensor_metrics.pt")

    out = server._get_metrics(tmp_path / "exp")  # must not raise
    if server._torch_weights_only_safe():
        assert out["per_run"][0]["tensor_metrics"]["w"] == [1.0, 2.0]
    else:
        assert "tensor_metrics" not in out["per_run"][0]  # safely skipped


def test_non_metric_pt_files_ignored(tmp_path):
    """model.pt / state_dict.pt must NOT be loaded as metrics."""
    from mushin.mcp.server import _get_metrics

    base = tmp_path / "exp" / "0"
    (base / ".hydra").mkdir(parents=True)
    OmegaConf.save(OmegaConf.create({"lr": 0.1}), base / ".hydra" / "config.yaml")
    torch.save({"accuracy": 0.8}, base / "fit_metrics.pt")  # a metric file
    torch.save({"layers": [1, 2, 3]}, base / "model.pt")  # model weights

    out = _get_metrics(tmp_path / "exp")
    assert "fit_metrics" in out["per_run"][0]
    assert "model" not in out["per_run"][0]


def test_to_jsonable_non_finite_in_array():
    out = _to_jsonable(np.array([1.0, np.inf, np.nan]))
    assert out == [1.0, "inf", "nan"]


def test_to_jsonable_non_finite_in_tensor():
    out = _to_jsonable(torch.tensor([1.0, float("inf")]))
    assert out == [1.0, "inf"]


def test_read_dataset_non_finite_stats(tmp_path):
    import xarray as xr

    from mushin.mcp.server import _read_dataset

    # All-NaN so xarray's skipna mean is also NaN (not skipped-to-finite).
    ds = xr.Dataset({"m": ("x", [float("nan"), float("nan")])}, coords={"x": [0, 1]})
    nc = tmp_path / "d.nc"
    ds.to_netcdf(nc, engine="scipy")

    out = _read_dataset(nc)
    assert out["data_vars"]["m"]["mean"] == "nan"  # non-finite normalized to string


def test_env_interpolation_not_resolved(tmp_path, monkeypatch):
    """A ${oc.env:...} interpolation in a config must NOT be resolved/leaked."""
    from mushin.mcp.server import _get_config

    monkeypatch.setenv("MUSHIN_TEST_SECRET", "topsecret")
    base = tmp_path / "exp" / "0"
    (base / ".hydra").mkdir(parents=True)
    (base / ".hydra" / "config.yaml").write_text(
        "token: ${oc.env:MUSHIN_TEST_SECRET}\n"
    )

    out = _get_config(base)
    assert "topsecret" not in str(out)  # secret never resolved
    assert out["config"]["token"] == "${oc.env:MUSHIN_TEST_SECRET}"  # kept raw


def test_job_order_uses_hydra_job_num(tmp_path):
    """Non-numeric run dir names must still order by recorded hydra.job.num."""
    from mushin.mcp.server import _get_config

    base = tmp_path / "exp"
    # name "zzz" is job 0, "aaa" is job 1 — lexicographic name order would swap them
    for name, num, lr in [("zzz", 0, 0.1), ("aaa", 1, 0.2)]:
        run = base / name
        (run / ".hydra").mkdir(parents=True)
        OmegaConf.save(OmegaConf.create({"lr": lr}), run / ".hydra" / "config.yaml")
        OmegaConf.save(
            OmegaConf.create({"hydra": {"job": {"num": num}}}),
            run / ".hydra" / "hydra.yaml",
        )

    assert _get_config(base, job=0)["config"]["lr"] == 0.1  # job.num 0 -> "zzz"
    assert _get_config(base, job=1)["config"]["lr"] == 0.2  # job.num 1 -> "aaa"


def test_server_root_defaults_to_cwd(tmp_path, monkeypatch):
    """No --root confines the server to the current directory, not the whole FS."""
    from mushin.mcp.server import _server_root

    monkeypatch.chdir(tmp_path)
    assert _server_root(None) == tmp_path.resolve()
    assert _server_root(tmp_path / "x") == (tmp_path / "x").resolve()


def test_job_sort_key_ignores_out_of_root_hydra_yaml(tmp_path):
    """A symlinked .hydra/hydra.yaml pointing outside --root must not be read."""
    from mushin.mcp.server import _job_sort_key

    root = tmp_path / "allowed"
    run = root / "exp" / "7"  # numeric dir name -> fallback key (0, 7, "")
    (run / ".hydra").mkdir(parents=True)
    outside = tmp_path / "evil_hydra.yaml"
    OmegaConf.save(OmegaConf.create({"hydra": {"job": {"num": 0}}}), outside)
    (run / ".hydra" / "hydra.yaml").symlink_to(outside)

    # If the outside file were read, the key would be (0, 0, "") (job.num 0).
    assert _job_sort_key(run / ".hydra", root.resolve()) == (0, 7, "")


@pytest.mark.skipif(
    omegaconf_yaml_loader_factory() is None,
    reason="OmegaConf 2.4.1 and later: the fast hydra.yaml read steps aside by design",
)
def test_job_sort_key_reads_hydra_yaml_without_omegaconf(tmp_path, monkeypatch):
    """The sort key takes the plain YAML read; the full OmegaConf load it
    replaced was most of describe_experiment's and get_metrics' time."""
    from mushin import _hydra, _hydra_yaml
    from mushin.mcp.server import _job_sort_key

    if _hydra_yaml.CParser is None:
        pytest.skip("PyYAML built without libyaml: reloads take OmegaConf's path")
    hydra_dir = tmp_path / "exp" / "zzz" / ".hydra"
    hydra_dir.mkdir(parents=True)
    # As Hydra writes it: only that text takes the fast path.
    (hydra_dir / "hydra.yaml").write_text(
        OmegaConf.to_yaml(OmegaConf.create({"hydra": {"job": {"num": 4}}}))
    )

    def _slow(*args, **kwargs):
        raise AssertionError("fell back to OmegaConf")

    monkeypatch.setattr(_hydra, "load_yaml", _slow)
    monkeypatch.setattr(OmegaConf, "create", staticmethod(_slow))
    # A fallback that failed would give the directory-name key (1, 0, "zzz").
    assert _job_sort_key(hydra_dir, None) == (0, 4, "")


def test_job_sort_key_prefers_the_runs_own_sidecar(tmp_path, monkeypatch):
    """The run's status sidecar orders it, as load_from_dir does, and its
    hydra.yaml is not parsed (the cost the sidecar removes) when both exist
    and the sidecar is not the older. A run without hydra.yaml sorts too."""
    import os

    from mushin._resume import STATUS_FILE, write_cell_status
    from mushin.mcp import server
    from mushin.mcp.server import _job_sort_key

    run = tmp_path / "exp" / "zzz"
    hydra_dir = run / ".hydra"
    hydra_dir.mkdir(parents=True)
    write_cell_status(
        run, status="completed", combo={}, attempt=1, job_num=4, choices={}
    )
    # Without the sidecar the key would be the directory name's, (1, 0, "zzz").
    assert _job_sort_key(hydra_dir, None) == (0, 4, "")

    OmegaConf.save(
        OmegaConf.create({"hydra": {"job": {"num": 9}}}), hydra_dir / "hydra.yaml"
    )
    t = (run / STATUS_FILE).stat().st_mtime_ns
    os.utime(hydra_dir / "hydra.yaml", ns=(t, t))

    def _parsed(path):
        raise AssertionError(f"parsed {path}")

    monkeypatch.setattr(server, "load_hydra_record", _parsed)
    assert _job_sort_key(hydra_dir, None) == (0, 4, "")


def test_job_sort_key_survives_an_unreadable_sidecar(tmp_path):
    """One damaged sidecar in a directory of runs costs that run its key, not
    the whole listing (the hydra.yaml read beside it already failed soft)."""
    from mushin._resume import STATUS_FILE
    from mushin.mcp.server import _job_sort_key

    run = tmp_path / "exp" / "7"
    (run / ".hydra").mkdir(parents=True)
    (run / STATUS_FILE).write_bytes(b"\xff\xfe{}")
    assert _job_sort_key(run / ".hydra", None) == (0, 7, "")


def test_job_sort_key_survives_a_sidecar_it_cannot_open(tmp_path, monkeypatch):
    """Finding a sidecar can raise (`Path.exists` does for a permission
    error); that run keeps its directory-name key. Anything else the read
    raises is a bug, and propagates."""
    from mushin.mcp import server

    run = tmp_path / "exp" / "7"
    (run / ".hydra").mkdir(parents=True)

    def denied(*a, **k):
        raise PermissionError(13, "Permission denied")

    monkeypatch.setattr(server, "sidecar_job_fields", denied)
    assert server._job_sort_key(run / ".hydra", None) == (0, 7, "")

    def broken(*a, **k):
        raise NameError("a bug in the reader")

    monkeypatch.setattr(server, "sidecar_job_fields", broken)
    with pytest.raises(NameError, match="a bug in the reader"):
        server._job_sort_key(run / ".hydra", None)


# YAML the readers fail on outside their own error types: PyYAML's int and
# timestamp constructors index into an empty scalar (IndexError,
# AttributeError), and OmegaConf asserts a quoted top-level string is a
# container (AssertionError). `load_yaml` raises each as YamlReadError.
_YAML_BEYOND_ITS_ERRORS = ["!!int", "hydra: !!int", "!!timestamp", '"1.5"']


@pytest.mark.parametrize("text", _YAML_BEYOND_ITS_ERRORS)
def test_a_run_whose_yaml_breaks_the_reader_is_still_listed(tmp_path, text):
    """A config or hydra.yaml the server did not write may hold no config;
    the run is listed with no config, saying why, ordered by its directory
    name, and the other runs are unaffected."""
    from mushin.mcp.server import _get_config, _job_sort_key, _load_runs

    exp = tmp_path / "exp"
    for name in ("7", "8"):
        (exp / name / ".hydra").mkdir(parents=True)
    OmegaConf.save(OmegaConf.create({"lr": 0.1}), exp / "8" / ".hydra" / "config.yaml")
    (exp / "7" / ".hydra" / "config.yaml").write_text(text)
    (exp / "7" / ".hydra" / "hydra.yaml").write_text(text)

    assert _job_sort_key(exp / "7" / ".hydra", None) == (0, 7, "")
    # In job order (7, then 8): the broken run with no config, the other
    # with its own.
    runs = _load_runs(exp)
    assert [r.cfg for r in runs] == [None, {"lr": 0.1}]
    # Each run is its own dir, as `load_experiment` names it; not the dir
    # above, which every run of a sweep shares.
    assert [r.working_dir for r in runs] == [str(exp / "7"), str(exp / "8")]
    assert list(runs[0].errors) == [".hydra/config.yaml"]
    assert runs[0].errors[".hydra/config.yaml"].startswith("YamlReadError: ")
    out = _get_config(exp)
    assert out["configs"] == [None, {"lr": 0.1}]
    assert out["config_errors"] == {"0": runs[0].errors[".hydra/config.yaml"]}


def test_job_sort_key_raises_a_bug_in_the_hydra_yaml_reader(tmp_path, monkeypatch):
    """Only a file that cannot be read or holds no config orders a run by
    its name; anything else the reader raises is a bug, and propagates."""
    from mushin.mcp import server

    run = tmp_path / "exp" / "7"
    (run / ".hydra").mkdir(parents=True)
    (run / ".hydra" / "hydra.yaml").write_text("hydra: {job: {num: 3}}\n")
    assert server._job_sort_key(run / ".hydra", None) == (0, 3, "")

    def broken(*a, **k):
        raise NameError("a bug in the reader")

    monkeypatch.setattr(server, "load_hydra_record", broken)
    with pytest.raises(NameError, match="a bug in the reader"):
        server._job_sort_key(run / ".hydra", None)


def test_job_sort_key_ignores_an_out_of_root_sidecar(tmp_path):
    """A symlinked status sidecar pointing outside --root must not be read."""
    from mushin._resume import STATUS_FILE, write_cell_status
    from mushin.mcp.server import _job_sort_key

    root = tmp_path / "allowed"
    run = root / "exp" / "7"  # numeric dir name -> fallback key (0, 7, "")
    (run / ".hydra").mkdir(parents=True)
    outside = tmp_path / "outside"
    outside.mkdir()
    write_cell_status(
        outside, status="completed", combo={}, attempt=1, job_num=0, choices={}
    )
    (run / STATUS_FILE).symlink_to(outside / STATUS_FILE)

    # If the outside sidecar were read, the key would be (0, 0, "").
    assert _job_sort_key(run / ".hydra", root.resolve()) == (0, 7, "")


def test_job_sort_key_defers_to_a_newer_hydra_yaml(tmp_path):
    """A sidecar older than the run's hydra.yaml is a previous sweep's record
    of a reused directory; hydra.yaml's job number is the current one."""
    import os

    from mushin._resume import STATUS_FILE, write_cell_status
    from mushin.mcp.server import _job_sort_key

    run = tmp_path / "exp" / "zzz"
    hydra_dir = run / ".hydra"
    hydra_dir.mkdir(parents=True)
    write_cell_status(
        run, status="completed", combo={}, attempt=1, job_num=4, choices={}
    )
    OmegaConf.save(
        OmegaConf.create({"hydra": {"job": {"num": 2}}}), hydra_dir / "hydra.yaml"
    )
    later = (run / STATUS_FILE).stat().st_mtime_ns + 10**9
    os.utime(hydra_dir / "hydra.yaml", ns=(later, later))
    assert _job_sort_key(hydra_dir, None) == (0, 2, "")


def test_job_sort_key_survives_a_symlink_loop_under_root(tmp_path):
    """A sidecar that is a symlink to itself cannot be resolved; the
    containment check treats it as not shown to be inside root, and the run
    keeps its directory-name key instead of the listing failing."""
    from mushin._resume import STATUS_FILE
    from mushin.mcp.server import _job_sort_key

    root = tmp_path / "allowed"
    run = root / "exp" / "7"
    (run / ".hydra").mkdir(parents=True)
    (run / STATUS_FILE).symlink_to(run / STATUS_FILE)
    assert _job_sort_key(run / ".hydra", root.resolve()) == (0, 7, "")


def test_legacy_nonzip_metrics_not_misread(tmp_path):
    """A legacy non-zip torch.save file is read where torch's weights_only
    loader reads it safely, and is otherwise reported unreadable: never read
    as garbage.

    Regression: torch 2.16 refuses that format under weights_only, where 2.6
    to 2.15 read it; the test took every torch from 2.6 to read it."""
    import pickle
    import zipfile

    from mushin.mcp import server

    base = tmp_path / "exp" / "0"
    (base / ".hydra").mkdir(parents=True)
    OmegaConf.save(OmegaConf.create({"lr": 0.1}), base / ".hydra" / "config.yaml")
    torch.save({"accuracy": 0.8}, base / "metrics.pt")  # modern zip format
    legacy = base / "legacy_metrics.pt"
    torch.save({"accuracy": 0.9}, legacy, _use_new_zipfile_serialization=False)
    assert not zipfile.is_zipfile(legacy)  # sanity: it really is non-zip

    try:
        torch.load(legacy, map_location="cpu", weights_only=True)
    except pickle.UnpicklingError:  # torch 2.16 on: not in that format
        weights_only_reads_it = False
    else:
        weights_only_reads_it = True

    out = server._get_metrics(tmp_path / "exp")  # must not raise
    assert out["per_run"][0]["metrics"]["accuracy"] == 0.8  # zip metric loads
    if server._torch_weights_only_safe() and weights_only_reads_it:
        # torch 2.6 to 2.15 read the legacy file safely via weights_only
        assert out["per_run"][0]["legacy_metrics"]["accuracy"] == 0.9
    else:
        # torch before 2.6, whose weights_only loader the server never uses,
        # or one that refuses the format there: the data-only loader fails
        # closed, and the run reports the file, never its header as data
        assert "legacy_metrics" not in out["per_run"][0]
        assert "legacy_metrics.pt" in out["unreadable"]["0"]


def test_tool_relative_path_resolved_under_root(tmp_path, monkeypatch):
    """A rooted server accepts client paths relative to root, not its launch dir."""
    from mushin.mcp.server import _get_metrics

    root = tmp_path / "outputs"
    _make_experiment(root / "exp")
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)

    out = _get_metrics("exp", root=root)  # relative to root, despite the CWD
    assert out["num_runs"] == 2


def test_describe_reports_flattened_metric_leaves(tmp_path):
    """metric_keys must be the flattened leaves get_metrics accepts, not stems."""
    from mushin.mcp.server import _describe_experiment

    base = tmp_path / "exp" / "0"
    (base / ".hydra").mkdir(parents=True)
    OmegaConf.save(OmegaConf.create({"lr": 0.1}), base / ".hydra" / "config.yaml")
    torch.save({"accuracy": [0.8, 0.9], "loss": [0.5, 0.4]}, base / "fit_metrics.pt")

    out = _describe_experiment(tmp_path / "exp")
    assert "fit_metrics.accuracy" in out["metric_keys"]
    assert "fit_metrics.loss" in out["metric_keys"]
    assert "fit_metrics" not in out["metric_keys"]  # bare stem no longer reported


def test_reduce_metrics_summarizes_list_metrics(tmp_path):
    """List-valued (per-epoch) metrics reduce by final value across runs."""
    from mushin.mcp.server import _get_metrics

    base = tmp_path / "exp"
    for i, accs in enumerate([[0.7, 0.8], [0.9, 1.0]]):  # final values 0.8, 1.0
        run = base / str(i)
        (run / ".hydra").mkdir(parents=True)
        OmegaConf.save(
            OmegaConf.create({"lr": 0.1 * (i + 1)}), run / ".hydra" / "config.yaml"
        )
        torch.save({"accuracy": accs}, run / "fit_metrics.pt")

    out = _get_metrics(base, reduce="mean")
    # mean of final-epoch accuracy across runs: mean(0.8, 1.0) == 0.9
    assert out["reduced"]["fit_metrics.accuracy"] == pytest.approx(0.9, abs=1e-6)


def _make_workflow_experiment(base: Path, accs=(0.8, 0.9)) -> Path:
    """Hydra multirun layout whose metrics live in the workflow JSON sidecar
    (mushin_metrics.json) rather than MetricsCallback .pt files."""
    import json

    for i, acc in enumerate(accs):
        run = base / str(i)
        (run / ".hydra").mkdir(parents=True)
        OmegaConf.save(
            OmegaConf.create({"lr": float(i)}), run / ".hydra" / "config.yaml"
        )
        (run / "mushin_metrics.json").write_text(json.dumps({"acc": acc}))
    return base


def test_get_metrics_reads_workflow_json_sidecar(tmp_path):
    # The resilient-sweep path stores metrics in mushin_metrics.json; the MCP
    # server must surface them, not report an empty per_run.
    from mushin.mcp.server import _get_metrics

    base = _make_workflow_experiment(tmp_path / "exp")
    out = _get_metrics(base, reduce="mean")
    assert out["num_runs"] == 2
    assert out["per_run"][0]["mushin_metrics"]["acc"] == pytest.approx(0.8)
    assert out["reduced"]["mushin_metrics.acc"] == pytest.approx(0.85)


def test_one_corrupt_config_does_not_kill_experiment(tmp_path):
    # A single half-written config.yaml (e.g. from a killed job) must not make
    # every query for the whole experiment raise; the run says why it has no
    # config.
    from mushin.mcp.server import _describe_experiment, _get_config, _get_metrics

    base = _make_experiment(tmp_path / "exp")
    (base / "1" / ".hydra" / "config.yaml").write_text(":\n- [broken")
    out = _get_metrics(base, reduce=None)
    assert out["num_runs"] == 2
    assert out["per_run"][0]["metrics"]["accuracy"] == pytest.approx(0.8, abs=1e-5)
    assert list(out["unreadable"]) == ["1"]
    (why,) = out["unreadable"]["1"].values()
    assert why.startswith("YamlReadError: ") and "config.yaml" in why
    assert _describe_experiment(base)["unreadable"] == out["unreadable"]
    assert _get_config(base, job=1) == {
        "path": str(base),
        "job": 1,
        "config": None,
        "config_error": why,
    }
    assert "config_error" not in _get_config(base, job=0)


def test_an_unreadable_metrics_file_is_reported_not_dropped(tmp_path):
    """A metrics file the server cannot read safely (a damaged archive, a
    pickle it refuses, a JSON file that is not JSON) is not served, and the
    run says which and why, rather than reading as a run without it."""
    from mushin.mcp.server import _describe_experiment, _get_metrics

    base = _make_experiment(tmp_path / "exp")
    (base / "1" / "metrics.pt").write_bytes(b"PK\x03\x04 not a zip")
    (base / "0" / "mushin_metrics.json").write_text("{not json", encoding="utf-8")
    out = _get_metrics(base)
    assert out["per_run"][1] == {}
    assert set(out["per_run"][0]) == {"metrics"}
    assert set(out["unreadable"]) == {"0", "1"}
    assert list(out["unreadable"]["0"]) == ["mushin_metrics.json"]
    assert out["unreadable"]["0"]["mushin_metrics.json"].startswith("JSONDecodeError")
    assert list(out["unreadable"]["1"]) == ["metrics.pt"]
    assert _describe_experiment(base)["unreadable"] == out["unreadable"]


def _failed_cell(base: Path, name: str, combo: dict) -> None:
    """``base / name`` as a failed cell leaves it: its record, which says
    it failed (the manifest, written after it, adds the error)."""
    from mushin._resume import write_cell_status

    write_cell_status(base / name, status="failed", combo=combo, attempt=1)


def test_get_failures_surfaces_manifest_and_traceback(tmp_path):
    """Failed cells are a primary reason to query a sweep; each failed
    cell's error (from the manifest) and its on-disk traceback must be
    reachable."""
    import json

    from mushin._resume import write_cell_status
    from mushin.mcp.server import _get_failures

    base = _make_experiment(tmp_path / "exp")
    write_cell_status(base / "0", status="completed", combo={"lr": 0.1}, attempt=1)
    _failed_cell(base, "1", {"lr": 0.2})
    (base / "1" / "mushin_error.txt").write_text("Traceback ...\nRuntimeError: boom")
    (base / "mushin_sweep_manifest.json").write_text(
        json.dumps(
            {
                "schema": 1,
                "params": ["lr"],
                "cells": {
                    "lr=0.1": {"dir": "0", "status": "completed"},
                    "lr=0.2": {"dir": "1", "status": "failed", "error": "boom"},
                },
            }
        )
    )
    out = _get_failures(base)
    assert out["count"] == 1
    (f,) = out["failures"]
    assert f["combo"] == "lr=0.2" and f["dir"] == "1" and f["error"] == "boom"
    assert "RuntimeError: boom" in f["traceback"]
    assert "unreadable" not in out


@pytest.mark.parametrize(
    "damage",
    [b"{not json", b"\xff\xfe{}", b"[" * 100_000],
    ids=["corrupt", "not-utf8", "too-deep"],
)
def test_get_failures_lists_failures_whatever_the_manifest(tmp_path, damage):
    """An unreadable manifest does not make a sweep's failures read as none:
    they are the cells' own records, as `show` lists them; only the errors
    the manifest held are missing, and the result says why.

    Regression: unreleased: get_failures read only the manifest, and one it
    could not read gave {"count": 0}, "the sweep had zero failures"."""
    from mushin.mcp.server import _get_failures

    seen = []

    class W(MultiRunMetricsWorkflow):
        @staticmethod
        def task(x):
            if x == 1:
                raise RuntimeError("boom")
            return dict(v=float(x))

    wd = tmp_path / "s"
    W().run(x=multirun([0, 1, 2]), working_dir=str(wd), on_error="nan")
    seen.append(_get_failures(wd))
    (wd / "mushin_sweep_manifest.json").write_bytes(damage)
    seen.append(_get_failures(wd))
    shown = [r["x"] for r in mushin.show(wd).rows if r["status"] == "failed"]
    assert shown == [1]
    for out in seen:
        assert out["count"] == 1
        (f,) = out["failures"]
        assert f["combo"] == "x=1" and "RuntimeError: boom" in f["traceback"]
    assert "boom" in seen[0]["failures"][0]["error"]
    assert seen[1]["failures"][0]["error"] is None
    assert list(seen[1]["unreadable"]) == ["mushin_sweep_manifest.json"]


def test_get_failures_raises_for_a_dir_it_cannot_list(tmp_path):
    """Only a directory that is not there, or cannot be listed, raises; a
    file in its place is no sweep directory."""
    from mushin.mcp.server import _get_failures

    (tmp_path / "f").write_text("not a dir")
    with pytest.raises(FileNotFoundError):
        _get_failures(tmp_path / "f")
    with pytest.raises(FileNotFoundError):
        _get_failures(tmp_path / "nope")


def test_get_failures_reads_a_traceback_an_earlier_release_wrote(tmp_path, monkeypatch):
    """Earlier releases wrote mushin_error.txt in the locale's encoding:
    on a cp1252 machine an accented path is not UTF-8, and must still read as
    itself there rather than as replacement characters."""
    import json
    import locale

    from mushin.mcp.server import _get_failures

    jose = "Jos" + chr(0xE9)
    base = _make_experiment(tmp_path / "exp")
    _failed_cell(base, "1", {"lr": 0.2})
    text = f'File "C:\\Users\\{jose}\\task.py", line 3\nRuntimeError: boom'
    (base / "1" / "mushin_error.txt").write_bytes(text.encode("cp1252"))
    (base / "mushin_sweep_manifest.json").write_text(
        json.dumps(
            {
                "schema": 1,
                "params": ["lr"],
                "cells": {"lr=0.2": {"dir": "1", "status": "failed"}},
            }
        ),
        encoding="utf-8",
    )
    # In UTF-8 mode too (PYTHONUTF8=1, which the agent guide recommends on
    # Windows), where getpreferredencoding() says utf-8 but the machine's code
    # page, the one the file was written in, is still cp1252.
    monkeypatch.setattr(locale, "getpreferredencoding", lambda *a: "utf-8")
    monkeypatch.setattr(locale, "getencoding", lambda: "cp1252")
    (f,) = _get_failures(base)["failures"]
    assert f"C:\\Users\\{jose}\\task.py" in f["traceback"]


def test_get_provenance_reads_per_run_records(tmp_path):
    import json

    from mushin.mcp.server import _get_provenance

    base = _make_experiment(tmp_path / "exp")
    for i in range(2):
        (base / str(i) / "mushin_provenance.json").write_text(
            json.dumps(
                {
                    "timestamp": "t",
                    "git": {"sha": f"sha{i}"},
                    "packages": {"torch": "2.6.0"},
                    "config": {"huge": "blob"},
                }
            )
        )
    out = _get_provenance(base)
    assert out["num_runs"] == 2
    assert out["runs"]["0"]["git"]["sha"] == "sha0"
    assert "config" not in out["runs"]["0"]  # omitted unless requested
    full = _get_provenance(base, include_config=True)
    assert full["runs"]["1"]["config"] == {"huge": "blob"}


def test_read_dataset_truncates_long_coords(tmp_path):
    """A 10^4-point coord axis must not be dumped verbatim into the response
    (context blowup); past a threshold it is summarized."""
    import numpy as np
    import xarray as xr

    from mushin.mcp.server import _read_dataset

    ds = xr.Dataset(
        {"y": (("step",), np.arange(5000.0))},
        coords={"step": np.arange(5000)},
    )
    p = tmp_path / "big.nc"
    ds.to_netcdf(p)
    out = _read_dataset(p)
    step = out["coords"]["step"]
    assert step["length"] == 5000
    assert len(step["first"]) <= 10 and len(step["last"]) <= 10
    assert step["first"][0] == 0 and step["last"][-1] == 4999


def test_get_metrics_summarizes_long_sequences(tmp_path):
    """Per-epoch metric curves of thousands of points return a size-safe
    summary, not the raw array."""
    import torch as _torch

    from mushin.mcp.server import _get_metrics

    base = _make_experiment(tmp_path / "exp")
    _torch.save({"curve": list(range(5000))}, base / "0" / "fit_metrics.pt")
    out = _get_metrics(base)
    curve = out["per_run"][0]["fit_metrics"]["curve"]
    assert curve["length"] == 5000 and curve["truncated"] is True
    assert curve["first"][0] == 0 and curve["last"][-1] == 4999


def test_main_without_mcp_extra_gives_actionable_hint(monkeypatch):
    """A core install has no `mcp` package, which only `create_server`
    imports: `mushin-mcp` says which extra to install.

    Regression: unreleased: the hint was given only when importing the
    server module failed, which no longer imports `mcp`, so a core install
    got a raw ModuleNotFoundError."""
    import sys

    import mushin.mcp.__main__ as cli

    # As a core install has it: importing `mcp` (or any module of it) fails.
    for name in [m for m in sys.modules if m == "mcp" or m.startswith("mcp.")]:
        monkeypatch.delitem(sys.modules, name)
    monkeypatch.setitem(sys.modules, "mcp", None)
    with pytest.raises(SystemExit, match=r"mushin-py\[mcp\]") as caught:
        cli.main([])
    cause = caught.value.__cause__
    assert isinstance(cause, ModuleNotFoundError)
    assert cause.name == "mcp" or cause.name.startswith("mcp."), cause.name


@pytest.mark.parametrize("name", ["anyio", "mcpx", None])
def test_main_raises_another_missing_module_as_it_is(monkeypatch, name):
    """Only the `mcp` package missing is the extra not installed: any other
    missing module (one of `mcp`'s own dependencies, one named like it) is
    raised as it is, not hidden behind the install hint."""
    import mushin.mcp.__main__ as cli

    def create_server(root):
        raise ModuleNotFoundError(f"No module named {name!r}", name=name)

    monkeypatch.setattr(cli, "create_server", create_server)
    with pytest.raises(ModuleNotFoundError) as caught:
        cli.main([])
    assert caught.value.name == name


def test_get_failures_missing_path_raises(tmp_path):
    """A mistyped path must raise like every sibling tool — returning
    {'count': 0} would tell an agent the sweep had zero failures."""
    from mushin.mcp.server import _get_failures

    with pytest.raises(FileNotFoundError):
        _get_failures(tmp_path / "no_such_sweep")


def test_get_provenance_missing_path_raises(tmp_path):
    """A mistyped path must raise, not report an empty-but-valid
    {'num_runs': 0} provenance record."""
    from mushin.mcp.server import _get_provenance

    with pytest.raises(FileNotFoundError):
        _get_provenance(tmp_path / "no_such_sweep")


@pytest.mark.parametrize(
    ("record", "hydra_run", "served"),
    [
        (None, None, True),
        (("completed", "R2"), "R2", True),
        (("failed", "R2"), "R2", False),
        (("running", "R2"), "R2", False),
        (("completed", "R1"), "R2", False),
    ],
    ids=["no-record", "own-completed", "failed", "running", "earlier-runs"],
)
def test_a_dir_serves_metrics_only_its_own_run_completed(
    tmp_path, record, hydra_run, served
):
    """A dir's mushin_metrics.json is served as its run's only when its
    record is completed and is the run its .hydra/ snapshot names: a job
    that died before its first record leaves an earlier run's record and
    metrics beside its own snapshot (#407). A dir without a record (a plain
    Hydra run) keeps serving its file."""
    import json
    import os

    from mushin._resume import STATUS_FILE, write_cell_status
    from mushin.mcp.server import _get_metrics

    run = tmp_path / "exp" / "0"
    (run / ".hydra").mkdir(parents=True)
    OmegaConf.save(OmegaConf.create({"lr": 0.1}), run / ".hydra" / "config.yaml")
    (run / "mushin_metrics.json").write_text(json.dumps({"acc": 0.5}))
    if record is not None:
        status, run_id = record
        write_cell_status(
            run, status=status, combo={"lr": 0.1}, attempt=1, run_id=run_id
        )
    if hydra_run is not None:
        hydra_yaml = run / ".hydra" / "hydra.yaml"
        hydra_yaml.write_text(f"hydra:\n  job:\n    mushin_run_id: {hydra_run}\n")
        # The snapshot is this run's, written after an earlier run's record.
        status_mtime = (run / STATUS_FILE).stat().st_mtime_ns
        os.utime(hydra_yaml, ns=(status_mtime + 10**9, status_mtime + 10**9))
    out = _get_metrics(tmp_path / "exp")
    got = out["per_run"][0].get("mushin_metrics")
    assert (got is not None) == served


@pytest.mark.parametrize("escaping", ["record", "hydra-yaml"])
def test_a_dir_whose_metadata_escapes_the_root_serves_no_metrics(tmp_path, escaping):
    """The record and hydra.yaml that decide whose a dir's metrics are must
    lie within --root, as `_job_sort_key` requires: one symlinked outside is
    not read, and the metrics it would vouch for are not served (#409)."""
    import json
    import os

    from mushin._resume import STATUS_FILE, write_cell_status
    from mushin.mcp.server import _get_metrics

    root = tmp_path / "allowed"
    run = root / "exp" / "0"
    (run / ".hydra").mkdir(parents=True)
    OmegaConf.save(OmegaConf.create({"lr": 0.1}), run / ".hydra" / "config.yaml")
    (run / "mushin_metrics.json").write_text(json.dumps({"acc": 0.5}))
    outside = tmp_path / "outside"
    outside.mkdir()
    if escaping == "record":
        write_cell_status(
            outside, status="completed", combo={"lr": 0.1}, attempt=1, run_id="R"
        )
        (run / STATUS_FILE).symlink_to(outside / STATUS_FILE)
    else:
        write_cell_status(run, status="completed", combo={"lr": 0.1}, attempt=1)
        (outside / "hydra.yaml").write_text("hydra:\n  job:\n    mushin_run_id: R\n")
        # Older than the record, so read, it would vouch for the metrics.
        os.utime(outside / "hydra.yaml", ns=(10**9, 10**9))
        (run / ".hydra" / "hydra.yaml").symlink_to(outside / "hydra.yaml")
    out = _get_metrics(root / "exp", root=root)
    assert out["per_run"][0].get("mushin_metrics") is None


def _pt_runs(base: Path, payloads, configs=None) -> Path:
    """One run dir per payload, each holding it as ``fit_metrics.pt``, and
    a config: one of ``configs``, saved by OmegaConf, or written as it is
    when it is YAML text (OmegaConf 2.4.1 builds no config holding keys
    equal only as text, which Hydra 1.3 on OmegaConf 2.3 writes)."""
    for i, payload in enumerate(payloads):
        run = base / str(i)
        (run / ".hydra").mkdir(parents=True)
        cfg = {"lr": 0.1 * (i + 1)} if configs is None else configs[i]
        path = run / ".hydra" / "config.yaml"
        if isinstance(cfg, str):
            path.write_text(cfg, encoding="utf-8")
        else:
            OmegaConf.save(OmegaConf.create(cfg), path)
        torch.save(payload, run / "fit_metrics.pt")
    return base


@pytest.mark.parametrize(
    "payloads",
    [
        # Keys equal only as strings, in one run (where `_to_jsonable` merges
        # them) and across two.
        [{"per_class": {1: 0.5, "1": 0.7}}],
        [{"per_class": {1: 0.5}}, {"per_class": {"1": 0.7}}],
    ],
)
def test_keys_equal_only_as_strings_are_ambiguous(tmp_path, payloads):
    """Two paths whose keys read the same as text give one key: it is served
    under `ambiguous_metric_keys` with both paths, and in no metric key,
    filtered `per_run` or reduction, where the two would read as one metric.

    Regression: round 2 (D3). `{1: 0.5, "1": 0.7}` was flattened after
    `_to_jsonable` had merged the two keys, so one value was served as the
    metric, and the other was lost."""
    from mushin.mcp.server import _describe_experiment, _get_metrics

    base = _pt_runs(tmp_path / "exp", payloads)
    paths = [["fit_metrics", "per_class", 1], ["fit_metrics", "per_class", "1"]]
    described = _describe_experiment(base)
    assert described["metric_keys"] == []
    assert described["ambiguous_metric_keys"] == {"fit_metrics.per_class.1": paths}
    out = _get_metrics(base, metrics=["1", "fit_metrics.per_class.1"], reduce="mean")
    assert out["per_run"] == [{}] * len(payloads)
    assert out["reduced"] == {}
    assert out["ambiguous_metric_keys"] == {"fit_metrics.per_class.1": paths}
    # Unfiltered, a run's metrics are served as written, but for two keys of
    # one mapping, which JSON cannot key apart: neither is served, and the
    # run's `unreadable` names the file and the keys.
    out = _get_metrics(base)
    if len(payloads) == 1:
        assert out["per_run"] == [{"fit_metrics": {"per_class": {}}}]
        why = out["unreadable"]["0"]["fit_metrics.pt"]
        assert "1, '1' at per_class" in why and "equal only as text" in why
        assert described["unreadable"] == out["unreadable"]
    else:
        assert out["per_run"] == [_to_jsonable({"fit_metrics": p}) for p in payloads]
        assert "unreadable" not in out


def test_config_keys_equal_only_as_text_are_not_merged(tmp_path):
    """A config whose keys are equal only as text is served without them,
    `config_error` naming them, while `ambiguous_params` keeps their typed
    paths; on OmegaConf 2.4.1 too, which builds no config from it.

    Regression: round 4 (G7). `get_config` served `{1: "a", "1": "b"}` as
    `{"1": "b"}`, one value under a key that named two. On OmegaConf 2.4.1
    the whole config was served as unreadable."""
    from mushin.mcp.server import _describe_experiment, _get_config

    base = _pt_runs(
        tmp_path / "exp",
        [{"acc": 0.5}, {"acc": 0.7}],
        configs=["lr: 0.1\n1: a\n'1': b\n", {"lr": 0.2}],
    )
    out = _get_config(base)
    assert out["configs"] == [{"lr": 0.1}, {"lr": 0.2}]
    assert "1, '1' at its top level" in out["config_errors"]["0"]
    assert set(out["config_errors"]) == {"0"}
    one = _get_config(base, job=0)
    assert one["config"] == {"lr": 0.1}
    assert one["config_error"] == out["config_errors"]["0"]
    described = _describe_experiment(base)
    assert described["ambiguous_params"] == {"1": [[1], ["1"]]}
    assert described["swept_params"] == {"lr": [0.1, 0.2]}
    assert ".hydra/config.yaml" in described["unreadable"]["0"]


def test_a_config_keeps_its_key_clash_reason_beside_the_same_cell_note(tmp_path):
    """A config with keys equal only as text, which is another run's
    snapshot beside the latest run's completed record of the same cell: its
    `config_error` gives both reasons, the left-out keys and that the config
    is the other run's, joined with "; ", and the record's metrics are
    served.

    Regression: unreleased (L6): the same-cell note replaced the key-clash
    reason, so `get_config` left keys out without saying why."""
    import os

    from mushin._resume import write_cell_status
    from mushin._sweep_io import write_metrics_sidecar
    from mushin.mcp.server import _get_config, _get_metrics

    sweep = tmp_path / "sweep"
    cell = sweep / "0"
    (cell / ".hydra").mkdir(parents=True)
    (sweep / "multirun.yaml").write_text("hydra:\n  job:\n    mushin_run_id: runB\n")
    # Run A's snapshot of the cell, written before run B's record.
    (cell / ".hydra" / "hydra.yaml").write_text(
        "hydra:\n  job:\n    num: 0\n    mushin_run_id: runA\n"
    )
    (cell / ".hydra" / "config.yaml").write_text("lr: 0.1\n1: int-key\n'1': str-key\n")
    old = cell.stat().st_mtime - 100
    for f in (cell / ".hydra").iterdir():
        os.utime(f, (old, old))
    digest = write_metrics_sidecar(cell, {"acc": 0.9})
    write_cell_status(
        cell,
        status="completed",
        combo={"lr": 0.1},
        run_id="runB",
        metrics=digest,
        job_num=0,
        choices={},
        attempt=1,
    )

    out = _get_config(sweep)
    metrics = _get_metrics(sweep)
    # Served alike on every OmegaConf: 2.4.1, which refuses such keys in a
    # config, gets the file's values from its own YAML parse instead.
    assert out["config"] == {"lr": 0.1}
    clash, note = out["config_error"].split("; ")
    assert "1, '1' at its top level" in clash and "equal only as text" in clash
    assert "'runA'" in note and "'runB'" in note and "may differ" in note
    assert metrics["per_run"] == [{"mushin_metrics": {"acc": 0.9}}]
    assert metrics["unreadable"] == {"0": {".hydra/config.yaml": out["config_error"]}}


# Keys a .pt file or a YAML config can hold, several equal as text.
_CLASHING_KEYS = st.one_of(
    st.integers(0, 2), st.sampled_from(["0", "1", "a", "True"]), st.booleans()
)
_PAYLOADS = st.recursive(
    st.integers(),
    lambda inner: (
        st.lists(inner, max_size=2) | st.dictionaries(_CLASHING_KEYS, inner, max_size=4)
    ),
    max_leaves=8,
)


def _walk_pairs(given, served):
    """Each (mapping given, mapping served) pair, matched up through lists
    and the entries served."""
    if isinstance(given, dict):
        yield given, served
        for k, v in given.items():
            if str(k) in served:
                yield from _walk_pairs(v, served[str(k)])
    elif isinstance(given, list):
        for g, s in zip(given, served, strict=True):
            yield from _walk_pairs(g, s)


@given(payload=_PAYLOADS)
@example(payload={"per_class": {1: 0.5, "1": 0.7}})
@example(payload={True: 1, "True": 2, 2: 3})
@example(payload=[{0: 1, "0": 2}])
def test_to_jsonable_never_serves_one_value_under_keys_that_name_two(payload):
    """Whatever keys a payload's mappings hold, `_to_jsonable` serves each
    entry whose key's text is its own, under that text, and no entry whose
    key's text another key shares; it reports each such set of keys, once,
    where it sits.

    Regression: round 4 (G7). `{1: 0.5, "1": 0.7}` was served as
    `{"1": 0.7}`, the other value lost under a key that named both."""
    clashes: list = []
    served = _to_jsonable(payload, clashes)
    reported = []
    for mapping, out in _walk_pairs(payload, served):
        texts: dict = {}
        for k in mapping:
            texts.setdefault(str(k), []).append(k)
        assert set(out) == {t for t, ks in texts.items() if len(ks) == 1}
        reported += [ks for ks in texts.values() if len(ks) > 1]
    assert sorted(map(repr, (ks for _, ks in clashes))) == sorted(map(repr, reported))


@given(config=st.dictionaries(_CLASHING_KEYS, _PAYLOADS, max_size=4))
@example(config={1: "a", "1": "b", "lr": 0.1})
@example(config={"opt": [{0: 1, "0": 2, "a": 3}], True: 1, "True": 2})
def test_a_config_is_served_without_its_clashing_keys_on_every_omegaconf(
    tmp_path_factory, config
):
    """Whatever keys equal only as text a config.yaml holds, at any depth,
    `get_config` serves the rest of it, as `_to_jsonable` serves the
    config, and `config_error` names those keys, on OmegaConf 2.3, which
    builds a config holding them, and on 2.4.1, which refuses to.

    Regression: round 9. On OmegaConf 2.4.1 such a config was served as
    unreadable, none of it served."""
    import yaml

    from mushin.mcp.server import _clash_reason, _get_config

    base = _pt_runs(
        tmp_path_factory.mktemp("exp"),
        [{"acc": 0.5}],
        configs=[yaml.safe_dump(config, sort_keys=False)],
    )
    served = _get_config(base, job=0)
    assert served["config"] == _to_jsonable(config)
    assert served.get("config_error") == _clash_reason(config)


def test_a_config_refused_for_more_than_its_clashing_keys_stays_unreadable(
    tmp_path,
):
    """A config OmegaConf refuses for another reason beside its keys equal
    only as text is served as unreadable, with OmegaConf's reason."""
    from mushin.mcp.server import _get_config

    # A null key, which YAML reads and OmegaConf refuses on every version.
    text = "1: a\n'1': b\nnull: c\n"
    base = _pt_runs(tmp_path / "exp", [{"acc": 0.5}], configs=[text])
    served = _get_config(base, job=0)
    assert served["config"] is None
    assert "KeyValidationError" in served["config_error"]


def test_a_filter_matches_a_full_key_or_a_leafs_own_key(tmp_path):
    """`metrics` names a leaf by its full key or by its own key, which may
    hold a dot: "val.acc" picks the leaf written under "val.acc", and "acc",
    the text after its last dot, picks nothing.

    Regression: round 2 (D3). The filter read the text after a key's last
    dot as the leaf's name, and `reduce` flattened the filtered keys again,
    so a key ending in a dot lost it."""
    from mushin.mcp.server import _get_metrics

    base = _pt_runs(
        tmp_path / "exp",
        [{"val.acc": 0.5, "loss.": 2.0}, {"val.acc": 0.7, "loss.": 4.0}],
    )
    assert _get_metrics(base, metrics=["acc"])["per_run"] == [{}, {}]
    out = _get_metrics(base, metrics=["val.acc", "loss."], reduce="mean")
    assert out["per_run"] == [
        {"fit_metrics.val.acc": 0.5, "fit_metrics.loss.": 2.0},
        {"fit_metrics.val.acc": 0.7, "fit_metrics.loss.": 4.0},
    ]
    assert out["reduced"] == {
        "fit_metrics.val.acc": pytest.approx(0.6),
        "fit_metrics.loss.": pytest.approx(3.0),
    }
    out = _get_metrics(base, metrics=["fit_metrics.val.acc"])
    assert out["per_run"] == [
        {"fit_metrics.val.acc": 0.5},
        {"fit_metrics.val.acc": 0.7},
    ]


def test_config_keys_two_paths_give_are_ambiguous_params(tmp_path):
    """A config key two paths give is listed under `ambiguous_params`, with
    its paths, rather than as one swept parameter mixing the two values; a
    key that ends in a dot keeps it."""
    from mushin.mcp.server import _describe_experiment

    base = _pt_runs(
        tmp_path / "exp",
        [{"acc": 0.5}, {"acc": 0.7}],
        configs=[{"opt.lr": 0.1, "seed.": 0}, {"opt": {"lr": 0.2}, "seed.": 1}],
    )
    out = _describe_experiment(base)
    assert out["ambiguous_params"] == {"opt.lr": [["opt.lr"], ["opt", "lr"]]}
    assert out["swept_params"] == {"seed.": [0, 1]}
