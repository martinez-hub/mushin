# SPDX-License-Identifier: MIT
import re
from pathlib import Path

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf

from mushin._hydra import omegaconf_yaml_loader_factory
from mushin.mcp.server import RootError, _resolve, _to_jsonable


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
    pytest.importorskip("mcp")  # the optional `mcp` extra
    from mushin.mcp.server import create_server

    server = create_server(root=None)
    assert server.name == "mushin"


def test_server_end_to_end_in_memory(tmp_path):
    """Exercise the server over the real MCP protocol via an in-memory client."""
    pytest.importorskip("mcp")
    import json

    import anyio  # a dependency of mcp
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
    pytest.importorskip("mcp")
    import anyio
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
    # The docs name the prompt and the resource as the server registers them,
    # in the forms each page uses (the MCP guide and llms.txt name them, the
    # For AI agents page shows Claude Code's slash command and @-mention).
    # Claude Code builds those from the name given to `claude mcp add`, which
    # the MCP guide's setup line fixes, not from the server's own name.
    [prompt_name] = [p.name for p in prompts.prompts]
    [resource_uri] = [str(r.uri) for r in resources.resources]
    repo = Path(__file__).resolve().parents[2]
    mcp_guide = (repo / "docs/guides/mcp.md").read_text(encoding="utf-8")
    [client_name] = re.findall(r"^claude mcp add (\S+) ", mcp_guide, re.M)
    assert client_name == server.name  # one name everywhere
    expected = {
        "docs/guides/mcp.md": (
            f"`{prompt_name}`",
            f"`{resource_uri}`",
            f"/{client_name}:{prompt_name} (MCP)",
        ),
        "docs/llms.txt": (f"`{prompt_name}`", f"`{resource_uri}`"),
        "docs/for-agents.md": (
            f"/{client_name}:{prompt_name} (MCP)",
            f"@{client_name}:{resource_uri}",
        ),
    }
    for page, names in expected.items():
        text = (repo / page).read_text(encoding="utf-8")
        for name in names:
            assert name in text, (page, name)


def test_main_builds_server_without_running(monkeypatch):
    pytest.importorskip("mcp")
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
    if server._TORCH_WEIGHTS_ONLY_SAFE:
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


def test_tensor_metrics_skipped_on_unsafe_torch(tmp_path):
    """A raw-tensor metrics file is skipped (never unsafely loaded) on old torch."""
    from mushin.mcp import server

    base = tmp_path / "exp" / "0"
    (base / ".hydra").mkdir(parents=True)
    OmegaConf.save(OmegaConf.create({"lr": 0.1}), base / ".hydra" / "config.yaml")
    torch.save({"w": torch.tensor([1.0, 2.0])}, base / "tensor_metrics.pt")

    out = server._get_metrics(tmp_path / "exp")  # must not raise
    if server._TORCH_WEIGHTS_ONLY_SAFE:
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

    monkeypatch.setattr(server, "read_hydra_job", _parsed)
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
# container (AssertionError).
_YAML_BEYOND_ITS_ERRORS = ["!!int", "hydra: !!int", "!!timestamp", '"1.5"']


@pytest.mark.parametrize("text", _YAML_BEYOND_ITS_ERRORS)
def test_a_run_whose_yaml_breaks_the_reader_is_still_listed(tmp_path, text):
    """A config or hydra.yaml the server did not write can make the YAML
    readers raise any type; the run is listed with no config, ordered by its
    directory name, and the other runs are unaffected."""
    from mushin.mcp.server import _job_sort_key, _load_runs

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
    """A legacy non-zip torch.save file must be skipped, never read as garbage."""
    import zipfile

    from mushin.mcp import server

    base = tmp_path / "exp" / "0"
    (base / ".hydra").mkdir(parents=True)
    OmegaConf.save(OmegaConf.create({"lr": 0.1}), base / ".hydra" / "config.yaml")
    torch.save({"accuracy": 0.8}, base / "metrics.pt")  # modern zip format
    legacy = base / "legacy_metrics.pt"
    torch.save({"accuracy": 0.9}, legacy, _use_new_zipfile_serialization=False)
    assert not zipfile.is_zipfile(legacy)  # sanity: it really is non-zip

    out = server._get_metrics(tmp_path / "exp")  # must not raise
    assert out["per_run"][0]["metrics"]["accuracy"] == 0.8  # zip metric loads
    if server._TORCH_WEIGHTS_ONLY_SAFE:
        # torch >= 2.6 reads the legacy file safely via weights_only
        assert out["per_run"][0]["legacy_metrics"]["accuracy"] == 0.9
    else:
        # older torch: data-only loader fails closed — skipped, not header garbage
        assert "legacy_metrics" not in out["per_run"][0]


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
    # every query for the whole experiment raise.
    from mushin.mcp.server import _get_metrics

    base = _make_experiment(tmp_path / "exp")
    (base / "1" / ".hydra" / "config.yaml").write_text(":\n- [broken")
    out = _get_metrics(base, reduce=None)
    assert out["num_runs"] == 2
    assert out["per_run"][0]["metrics"]["accuracy"] == pytest.approx(0.8, abs=1e-5)


def test_get_failures_surfaces_manifest_and_traceback(tmp_path):
    """Failed cells are a primary reason to query a sweep; the manifest's
    failed entries (and the on-disk traceback) must be reachable."""
    import json

    from mushin.mcp.server import _get_failures

    base = _make_experiment(tmp_path / "exp")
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


def test_get_failures_reads_a_traceback_an_earlier_release_wrote(tmp_path, monkeypatch):
    """Earlier releases wrote mushin_error.txt in the locale's encoding:
    on a cp1252 machine an accented path is not UTF-8, and must still read as
    itself there rather than as replacement characters."""
    import json
    import locale

    from mushin.mcp.server import _get_failures

    jose = "Jos" + chr(0xE9)
    base = _make_experiment(tmp_path / "exp")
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
    import mushin.mcp.__main__ as cli

    monkeypatch.setattr(cli, "create_server", None)  # simulate core install
    with pytest.raises(SystemExit, match=r"mushin-py\[mcp\]"):
        cli.main([])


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
