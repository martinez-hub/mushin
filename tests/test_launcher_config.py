# Copyright 2023, MASSACHUSETTS INSTITUTE OF TECHNOLOGY
# SPDX-License-Identifier: MIT
"""`run(launcher=..., launcher_config=...)`: launcher fields without hand-rolled
`hydra.launcher.*` override strings, and an actionable error when the launcher
plugin itself is not installed."""

from __future__ import annotations

import dataclasses
import os
import sys
from pathlib import Path
from typing import Any

import pytest

from mushin import multirun
from mushin.workflows import MultiRunMetricsWorkflow


class _W(MultiRunMetricsWorkflow):
    @staticmethod
    def task(a):
        return dict(m=float(a))


def test_launcher_config_fields_reach_the_launcher(tmp_path):
    # n_jobs is a real joblib-launcher field: the sweep must complete with it.
    wf = _W()
    wf.run(
        a=multirun([1, 2]),
        launcher="joblib",
        launcher_config={"n_jobs": 1},
        working_dir=str(tmp_path / "s"),
    )
    assert wf.is_complete


def test_launcher_config_bogus_field_errors(tmp_path):
    # Proof the fields actually reach the launcher config: an unknown key is
    # rejected by Hydra's structured launcher config, not silently dropped.
    with pytest.raises(Exception, match="bogus_field"):
        _W().run(
            a=multirun([1]),
            launcher="joblib",
            launcher_config={"bogus_field": 3},
            working_dir=str(tmp_path / "s"),
        )


def test_launcher_config_requires_launcher(tmp_path):
    with pytest.raises(ValueError, match="launcher_config.*launcher"):
        _W().run(
            a=multirun([1]),
            launcher_config={"n_jobs": 1},
            working_dir=str(tmp_path / "s"),
        )


@pytest.mark.parametrize(
    "launcher",
    [
        "submitit_slurm",
        "submitit_local",
        # mushin's own, which run() routes those to (#345)
        "mushin_submitit_slurm",
        "mushin_submitit_local",
    ],
)
def test_missing_submitit_launcher_names_the_slurm_extra(launcher):
    """The first error every cluster user hits: the launcher plugin isn't
    installed. The message must say what to pip install, the `slurm` extra
    (which holds the plugin's floor), not just Hydra's raw 'Could not find'
    listing. The dev group installs the plugin (#344), so this hands the hint
    Hydra's error directly; the rq test below takes the same hint through
    `run()`."""
    from hydra.errors import MissingConfigException

    from mushin.workflows import _with_launcher_hint

    error = MissingConfigException(
        f"Could not find 'hydra/launcher/{launcher}'", f"hydra/launcher/{launcher}"
    )
    hinted = _with_launcher_hint(error, launcher)
    assert isinstance(hinted, MissingConfigException)
    assert 'pip install "mushin-py[slurm]"' in str(hinted)


@pytest.mark.parametrize("values", [[1], ["true", "y"]])
def test_a_missing_launcher_is_named_wherever_hydra_meets_it(tmp_path, values):
    """A swept string Hydra reads back differently has the sweep's config
    composed before launch (#319); a missing launcher fails there, with the
    same install hint as in the launch."""
    from hydra.errors import MissingConfigException

    try:
        import hydra_plugins.hydra_rq_launcher  # noqa: F401

        pytest.skip("hydra-rq-launcher installed; missing-plugin path unreachable")
    except ImportError:
        pass

    with pytest.raises(MissingConfigException, match="pip install hydra-rq-launcher"):
        _W().run(a=multirun(values), launcher="rq", working_dir=str(tmp_path / "s"))


@pytest.mark.parametrize(
    "plugin, error",
    [
        (dict(launcher="rq"), "pip install hydra-rq-launcher"),
        (dict(sweeper="mushin_absent"), "hydra/sweeper/mushin_absent"),
    ],
)
def test_a_dry_run_previews_a_sweep_whose_plugin_is_not_installed_here(
    tmp_path, monkeypatch, plugin, error
):
    """A dry run previews a sweep of several values whose launcher or
    sweeper plugin is not installed where it runs (a cluster sweep
    previewed on a laptop), and a real run fails in `launch`, with Hydra's
    error and, for a launcher, the install hint. The guard on values that
    reach the task as one composes without the launcher, which types no
    task field, and with the sweeper, which it compares under too; where
    that sweeper's plugin is not installed, the compose fails and the guard
    compares nothing.

    Regression: unreleased (round 14, M6): the guard composed the sweep's
    config with the launcher and sweeper, before the dry-run preview, so a
    dry run raised Hydra's error for the missing plugin."""
    from hydra.errors import MissingConfigException

    import mushin.workflows as w

    try:
        import hydra_plugins.hydra_rq_launcher  # noqa: F401

        pytest.skip("hydra-rq-launcher installed; missing-plugin path unreachable")
    except ImportError:
        pass

    composed, launched = [], []
    compose, launch = w._composed_for_launch, w.launch

    def counted(*args, **kwargs):
        composed.append(list(args[1]))
        return compose(*args, **kwargs)

    def entered(*args, **kwargs):
        launched.append(True)
        return launch(*args, **kwargs)

    monkeypatch.setattr(w, "_composed_for_launch", counted)
    monkeypatch.setattr(w, "launch", entered)
    summary = _W().run(
        a=multirun([1, 2]), dry_run=True, working_dir=str(tmp_path / "d"), **plugin
    )
    assert summary["num_cells"] == 2
    assert not launched
    with pytest.raises(MissingConfigException, match=error):
        _W().run(a=multirun([1, 2]), working_dir=str(tmp_path / "s"), **plugin)
    assert launched
    if "sweeper" in plugin:
        assert composed
        assert all("hydra/sweeper=mushin_absent" in tried for tried in composed)
    else:
        assert len(composed) == 2
        assert not [o for c in composed for o in c if "launcher" in o]


def test_launcher_config_dict_value_emits_hydra_dict_grammar():
    """Dict-valued launcher fields (the documented
    additional_parameters={"requeue": True}) must serialize to Hydra's dict
    grammar and parse back as a dict — not a quoted Python repr string that
    fails the structured launcher config's validation."""
    from hydra.core.override_parser.overrides_parser import OverridesParser

    from mushin.workflows import _to_override_element

    s = _to_override_element({"requeue": True, "count": 2, "qos": "low"})
    parsed = OverridesParser.create().parse_override(f"++x={s}").value()
    assert parsed == {"requeue": True, "count": 2, "qos": "low"}


def _stand_in_slurm(tmp_path, monkeypatch) -> Path:
    """`sbatch` and `srun` stand-ins on PATH: sbatch keeps the script it is
    given at the returned path and answers as SLURM does, so a job is
    submitted that never runs."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    script = tmp_path / "job.sh"
    (bin_dir / "sbatch").write_text(
        f'#!/bin/sh\ncp "$1" "{script}"\necho "Submitted batch job 4242"\n'
    )
    (bin_dir / "srun").write_text("#!/bin/sh\nexit 0\n")
    for tool in bin_dir.iterdir():
        tool.chmod(0o755)
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")
    return script


def _slurm_config(helper: str):
    """A launcher config holding `additional_parameters`, as ``helper``
    writes it."""
    import mushin

    if helper == "slurm":
        return mushin.slurm(additional_parameters={"requeue": True}, check=False)
    if helper == "mapping":
        return {"additional_parameters": {"requeue": True}}
    from mushin.lightning import submitit_slurm_config

    return submitit_slurm_config(
        nodes=1, gpus_per_node=1, additional_parameters={"requeue": True}
    )


@pytest.mark.skipif(sys.platform == "win32", reason="stand-in sbatch and srun")
@pytest.mark.parametrize("helper", ["slurm", "mapping", "submitit_slurm_config"])
def test_a_mapping_launcher_field_reaches_the_job_script(tmp_path, monkeypatch, helper):
    """`additional_parameters`, as `mushin.slurm`, `submitit_slurm_config`
    and the SLURM guide pass it. Its keys are not fields of the node's
    empty default, so a plain `hydra.launcher.additional_parameters=`
    override failed to merge them and nothing was submitted."""
    pytest.importorskip("submitit")
    script = _stand_in_slurm(tmp_path, monkeypatch)
    summary = _W().run(
        a=multirun([1]),
        working_dir=str(tmp_path / "s"),
        launcher="submitit_slurm",
        launcher_config=_slurm_config(helper),
        wait=False,
    )
    assert summary["job_ids"] == ["4242"]
    assert "#SBATCH --requeue" in script.read_text().splitlines()


@pytest.mark.skipif(sys.platform == "win32", reason="stand-in sbatch and srun")
@pytest.mark.parametrize(("timeouts", "flagged"), [(2, True), (0, False)])
def test_a_job_requeued_at_its_time_limit_asks_slurm_to_allow_it(
    tmp_path, monkeypatch, timeouts, flagged
):
    """With `max_num_timeout` above 0, the job script asks for `--requeue`:
    a cluster whose `JobRequeue` is 0 refuses submitit's `scontrol requeue`
    of a job submitted without it (#419). Mutant caught: the flag not
    reaching the script the launcher submits."""
    monkeypatch.delenv("SBATCH_NO_REQUEUE", raising=False)
    script = _stand_in_slurm(tmp_path, monkeypatch)
    _W().run(
        a=multirun([1]),
        working_dir=str(tmp_path / "s"),
        launcher="submitit_slurm",
        launcher_config={"max_num_timeout": timeouts},
        wait=False,
    )
    assert ("#SBATCH --requeue" in script.read_text().splitlines()) is flagged


@pytest.mark.skipif(sys.platform == "win32", reason="stand-in sbatch and srun")
def test_a_requeue_slurm_is_told_to_refuse_is_refused_before_anything_is_written(
    tmp_path, monkeypatch
):
    """Refused in the launcher's `setup`, before Hydra writes the sweep's
    `multirun.yaml` or anything is submitted. The stand-in sbatch keeps a
    launch that is not refused off any real SLURM on the host."""
    script = _stand_in_slurm(tmp_path, monkeypatch)
    wd = tmp_path / "s"
    with pytest.raises(ValueError, match="no_requeue=True in additional_parameters"):
        _W().run(
            a=multirun([1]),
            working_dir=str(wd),
            launcher="submitit_slurm",
            launcher_config={
                "max_num_timeout": 1,
                "additional_parameters": {"no_requeue": True},
            },
            wait=False,
        )
    assert not (wd / "multirun.yaml").exists()
    assert not script.exists()


def test_a_mapping_under_a_field_the_launcher_lacks_is_refused(tmp_path):
    """A mapping is merged with `++`, which would add a field the launcher
    lacks, and joblib's ignores one: it is refused as a scalar is, before
    any cell runs."""
    with pytest.raises(Exception, match="Could not override 'hydra.launcher.bogus'"):
        _W().run(
            a=multirun([1]),
            launcher="joblib",
            launcher_config={"bogus": {"n_jobs": 1}},
            working_dir=str(tmp_path / "s"),
        )
    assert not (tmp_path / "s").exists()


def test_a_mapping_merges_into_what_the_field_holds():
    """Into the launcher's own entries, as Hydra composes run()'s overrides:
    a key the field holds keeps its value unless the mapping gives one."""
    import hydra_plugins.hydra_submitit_launcher  # noqa: F401 - declared: must import, not skip
    from hydra import compose, initialize

    from mushin._hydra import VERSION_BASE_DEFAULT, version_base_kwargs
    from mushin.workflows import _launcher_config_overrides

    given = _launcher_config_overrides({"additional_parameters": {"given": 2}})
    with initialize(config_path=None, **version_base_kwargs(VERSION_BASE_DEFAULT)):
        cfg = compose(
            overrides=[
                "hydra/launcher=submitit_slurm",
                "++hydra.launcher.additional_parameters={kept:1,given:1}",
                *given,
            ],
            return_hydra_config=True,
        )
    assert cfg.hydra.launcher.additional_parameters == {"kept": 1, "given": 2}


def test_launcher_config_none_value_emits_null():
    """None must serialize to Hydra null, not the string 'None' (which would
    submit e.g. partition="None" to SLURM)."""
    from hydra.core.override_parser.overrides_parser import OverridesParser

    from mushin.workflows import _to_override_element

    assert _to_override_element(None) == "null"
    parsed = OverridesParser.create().parse_override("++x=null").value()
    assert parsed is None


def test_robustness_curve_forwards_launcher_config(tmp_path):
    """RobustnessCurve.run must forward launcher_config like the other
    workflows — a bogus field must be rejected by the launcher config, not
    silently dropped (which would submit with plugin-default resources)."""
    from mushin.workflows import RobustnessCurve

    class RC(RobustnessCurve):
        @staticmethod
        def task(epsilon):
            return dict(result=float(epsilon))

    with pytest.raises(Exception, match="bogus_field"):
        RC().run(
            epsilon=[0.0, 1.0],
            launcher="joblib",
            launcher_config={"bogus_field": 3},
            working_dir=str(tmp_path / "s"),
        )


@dataclasses.dataclass
class _OnCluster:
    """A config whose defaults list names a launcher not installed here."""

    defaults: list[Any] = dataclasses.field(
        default_factory=lambda: ["_self_", {"override hydra/launcher": "rq"}]
    )
    x: float = 1.0


class _Cluster(MultiRunMetricsWorkflow):
    def __init__(self):
        super().__init__(eval_task_cfg=_OnCluster)

    @staticmethod
    def task(x):
        return dict(v=float(x))


#: Two ints a `float` field reads as one value, not equal in Python, which
#: refuses equal values (True and 1, 1 and 1.0) before the guard composes.
_AS_ONE = [2**53, 2**53 + 1]


def test_the_guard_composes_with_the_launcher_the_call_picks_over_the_configs(
    tmp_path,
):
    """A config whose defaults list names a launcher not installed here,
    run with another (`launcher="basic"`): the guard on values that reach
    the task as one composes as `launch` does, with the call's launcher, so
    2**53 and 2**53 + 1, which a `float` field reads as one value (and
    Python does not), are refused, on a dry run too, and a sweep
    of distinct values runs. Without the call's launcher the config
    composes neither way, and `launch` says why, as on main, while a dry
    run previews.

    Regression: unreleased (round 15, N1): the guard composed only without
    the call's launcher, which took the config's uninstalled one, failed,
    and compared nothing, so both jobs ran and one result was lost."""
    from hydra.errors import MissingConfigException

    try:
        import hydra_plugins.hydra_rq_launcher  # noqa: F401

        pytest.skip("hydra-rq-launcher installed; missing-plugin path unreachable")
    except ImportError:
        pass

    for dry_run in (True, False):
        with pytest.raises(ValueError, match="duplicate sweep values"):
            _Cluster().run(
                x=multirun(_AS_ONE),
                launcher="basic",
                dry_run=dry_run,
                working_dir=str(tmp_path / "dup"),
            )
    assert not (tmp_path / "dup").exists()
    wf = _Cluster()
    wf.run(x=multirun([1, 2]), launcher="basic", working_dir=str(tmp_path / "s"))
    assert wf.is_complete and wf.to_xarray().sizes == {"x": 2}
    assert _Cluster().run(x=multirun(_AS_ONE), dry_run=True)["num_cells"] == 2
    with pytest.raises(MissingConfigException, match="hydra/launcher/rq"):
        _Cluster().run(x=multirun(_AS_ONE), working_dir=str(tmp_path / "rq"))
