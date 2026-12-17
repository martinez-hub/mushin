# Copyright 2023, MASSACHUSETTS INSTITUTE OF TECHNOLOGY
# SPDX-License-Identifier: MIT
"""Behaviours of mushin's launch through Hydra (`mushin._hydra`) that no
other test pinned: what the launch composes and passes on to Hydra's
multirun, what its logging leaves behind, the sweep dir `sweep_dir`
resolves against the same config, and the helpers around them
(`subdir_depth`, `resolve_version_base`, `forget_config`, `yaml_config`'s
node limit).

Each test runs its sweep in this process with Hydra's basic launcher.
"""

from __future__ import annotations

import dataclasses
import hashlib
import logging
import warnings
from pathlib import Path

import pytest
from hydra.core.hydra_config import HydraConfig
from hydra.types import RunMode
from omegaconf import OmegaConf

from mushin import _hydra
from mushin._hydra import (
    NODE_LIMIT_ENV,
    VERSION_BASE_DEFAULT,
    YAML_READ_NODE_LIMIT,
    LaunchLogging,
    NotSet,
    UnresolvedSweepDir,
    forget_config,
    hydra_at_least_14,
    initialized,
    launch,
    resolve_version_base,
    subdir_depth,
    sweep_dir,
    yaml_config,
)

#: The name the launches here store their config under, and their job name.
_CONFIG_NAME = "mushin_t_launch"
_JOB_NAME = "mushin_t_job"

#: An environment variable no test sets: a value reading it does not resolve.
_UNSET = "MUSHIN_T_UNSET"


def _dir_override(path) -> str:
    """``hydra.sweep.dir`` set to ``path`` as Hydra's override grammar reads
    it: quoted, with forward slashes (a Windows path's backslashes would be
    read as escapes)."""
    return f"hydra.sweep.dir='{Path(path).as_posix()}'"


def _launch(config, task, tmp_path, overrides=(), **given):
    """`launch` as run() calls it, with its defaults, into a sweep dir under
    ``tmp_path`` unless ``overrides`` names one."""
    kwargs = dict(
        version_base=VERSION_BASE_DEFAULT,
        to_dictconfig=False,
        config_name=_CONFIG_NAME,
        job_name=_JOB_NAME,
        with_log_configuration=True,
    )
    kwargs.update(given)
    if not any(o.startswith("hydra.sweep.dir=") for o in overrides):
        overrides = [*overrides, _dir_override(tmp_path / "sweep")]
    return launch(config, task, overrides=list(overrides), **kwargs)


def _sweep_dir(config, overrides, **given):
    """`sweep_dir` as run() calls it, with its defaults."""
    kwargs = dict(
        version_base=VERSION_BASE_DEFAULT,
        to_dictconfig=False,
        config_name=_CONFIG_NAME,
        job_name=_JOB_NAME,
    )
    kwargs.update(given)
    return sweep_dir(config, overrides=list(overrides), **kwargs)


@pytest.fixture
def fresh_loggers():
    """No logger named ``mushin_t_*`` before or after the test, so each test
    here makes its own, as a script's first use of a name does."""

    def drop():
        manager = logging.Logger.manager
        for name in [n for n in manager.loggerDict if n.startswith("mushin_t_")]:
            del manager.loggerDict[name]

    drop()
    yield
    drop()


def _state(logger: logging.Logger) -> tuple:
    return (
        logger.level,
        logger.propagate,
        logger.disabled,
        [id(h) for h in logger.handlers],
        [id(f) for f in logger.filters],
    )


#: A logger as `logging.getLogger` first makes it.
_NEW = (logging.NOTSET, True, False, [], [])


# --- what a launch's logging configures (LaunchLogging.note) ---------------------


def _composed(overrides):
    """The sweep's config as `launch` has Hydra's multirun compose it (the
    config `LaunchLogging.note` is given), from ``overrides``."""
    with initialized(
        {"x": 1},
        to_dictconfig=False,
        config_name=_CONFIG_NAME,
        job_name=_JOB_NAME,
        version_base=VERSION_BASE_DEFAULT,
    ) as global_hydra:
        return global_hydra.hydra.compose_config(
            config_name=_CONFIG_NAME,
            overrides=list(overrides),
            run_mode=RunMode.MULTIRUN,
            with_log_configuration=False,
        )


#: Overrides of a sweep's logging, what `LaunchLogging.note` reads off the
#: config they compose (each logger the configs name, True where a
#: `dictConfig` configures it, False where `hydra.verbose` only sets it to
#: DEBUG), and whether a `dictConfig` of either config disables every logger
#: that exists. Hydra's own `hydra_logging` names `logging_example`.
_NOTED = {
    "hydra's defaults": ([], {"logging_example": True}, False),
    "a verbose name": (
        ["hydra.verbose=mushin_t_a"],
        {"logging_example": True, "mushin_t_a": False},
        False,
    ),
    "verbose names": (
        ["hydra.verbose=[mushin_t_a,mushin_t_b]"],
        {"logging_example": True, "mushin_t_a": False, "mushin_t_b": False},
        False,
    ),
    "verbose true (the root logger, which every launch configures)": (
        ["hydra.verbose=true"],
        {"logging_example": True},
        False,
    ),
    "a job logging logger": (
        ["+hydra.job_logging.loggers.mushin_t_job.level=INFO"],
        {"logging_example": True, "mushin_t_job": True},
        False,
    ),
    "a verbose name a config configures too": (
        [
            "hydra.verbose=[mushin_t_job]",
            "+hydra.job_logging.loggers.mushin_t_job.level=INFO",
        ],
        {"logging_example": True, "mushin_t_job": True},
        False,
    ),
    "a config disabling the existing loggers": (
        ["hydra.job_logging.disable_existing_loggers=true"],
        {"logging_example": True},
        True,
    ),
    "a config naming no disable_existing_loggers (dictConfig's default)": (
        ["~hydra.hydra_logging.disable_existing_loggers"],
        {"logging_example": True},
        True,
    ),
    "an incremental config, which disables nothing": (
        [
            "hydra.job_logging.disable_existing_loggers=true",
            "+hydra.job_logging.incremental=true",
        ],
        {"logging_example": True},
        False,
    ),
    "a config whose root is null, which is not given to dictConfig": (
        [
            "hydra.job_logging.root=null",
            "+hydra.job_logging.loggers.mushin_t_job.level=INFO",
            "hydra.job_logging.disable_existing_loggers=true",
        ],
        {"logging_example": True},
        False,
    ),
    "the config after one whose root is null": (
        [
            "hydra.hydra_logging.root=null",
            "+hydra.job_logging.loggers.mushin_t_job.level=INFO",
        ],
        {"mushin_t_job": True},
        False,
    ),
    "the config after one that does not resolve": (
        [
            f"hydra.hydra_logging.disable_existing_loggers=${{oc.env:{_UNSET}}}",
            "+hydra.job_logging.loggers.mushin_t_job.level=INFO",
        ],
        {"mushin_t_job": True},
        False,
    ),
    "a verbose value that does not resolve": (
        [f"hydra.verbose=${{oc.env:{_UNSET}}}"],
        {"logging_example": True},
        False,
    ),
}


@pytest.mark.parametrize("case", list(_NOTED))
def test_a_launch_notes_what_its_logging_configs_configure(monkeypatch, case):
    """For a sweep's logging config (Hydra's defaults, ``hydra.verbose`` as a
    name, a list or ``true``, loggers ``hydra_logging`` or ``job_logging``
    names, ``disable_existing_loggers`` set, unset or with ``incremental``,
    a config whose ``root`` is null, a value that does not resolve),
    `LaunchLogging.note` records each logger a ``dictConfig`` of either
    config configures (True) or ``hydra.verbose`` only sets to DEBUG
    (False), and whether either disables every logger that exists, as
    ``dictConfig`` reads them: what `_callers_logging` then leaves as new
    loggers once the launch is over. A config Hydra does not give to
    ``dictConfig`` (a null ``root``), or one that does not resolve (Hydra
    fails on it first), configures nothing, and the other is still read."""
    monkeypatch.delenv(_UNSET, raising=False)
    overrides, loggers, disables = _NOTED[case]
    noted = LaunchLogging()
    noted.note(_composed(overrides))
    assert noted.loggers == loggers
    assert noted.disables_existing is disables


#: Whether ``mushin_t_late`` was disabled as each job of `_logging_task`
#: started (None: not made yet).
_LATE: list = []


def _logging_task(cfg):
    """A job that makes a logger of its own and disables it, as a library
    the task imports may, and makes a second one in the first job (which
    the next job's ``dictConfig`` may disable), recording that one's state
    as each job starts."""
    logging.getLogger("mushin_t_own").disabled = True
    late = logging.Logger.manager.loggerDict.get("mushin_t_late")
    _LATE.append(None if late is None else late.disabled)
    logging.getLogger("mushin_t_late")


def test_a_launch_leaves_the_loggers_its_config_names_as_new_ones(
    tmp_path, fresh_loggers
):
    """A sweep whose config sets a logger to DEBUG (``hydra.verbose``) and
    configures another (``hydra.job_logging.loggers``), neither of which the
    caller had: once the launch returns, both are as new loggers are (no
    level, no handlers, propagating, enabled), not as the launch set them.
    A logger the task made and disabled, which neither config configures
    nor disables, is left as the task left it. (Hydra's own logging is off
    here, ``hydra/hydra_logging=none``: Hydra's basic launcher applies it
    again after each job, and its ``dictConfig`` enables every logger it
    does not configure.)"""
    _LATE.clear()
    _launch(
        {"x": 1},
        _logging_task,
        tmp_path,
        overrides=[
            "hydra/hydra_logging=none",
            "hydra.verbose=[mushin_t_verbose]",
            "+hydra.job_logging.loggers.mushin_t_named.level=WARNING",
            "+hydra.job_logging.loggers.mushin_t_named.propagate=false",
        ],
    )
    manager = logging.Logger.manager
    for name in ("mushin_t_verbose", "mushin_t_named"):
        assert _state(manager.loggerDict[name]) == _NEW, name
    assert manager.loggerDict["mushin_t_own"].disabled is True


def test_a_launch_whose_logging_disables_existing_loggers_reenables_those_it_made(
    tmp_path, fresh_loggers
):
    """A sweep whose job logging disables every logger that exists
    (``disable_existing_loggers``): a logger its first job made, which the
    second job's ``dictConfig`` disabled, is enabled again once the launch
    returns, as a logger the caller had not made is left as new. Left
    disabled, a logger a library the task imports made in one job stayed
    so for the rest of the process. (Hydra's own logging is off, as in the
    test above: its ``dictConfig`` after each job would enable the logger
    itself.)"""
    _LATE.clear()
    _launch(
        {"x": 1},
        _logging_task,
        tmp_path,
        overrides=[
            "x=1,2",
            "hydra/hydra_logging=none",
            "hydra.job_logging.disable_existing_loggers=true",
        ],
    )
    # The second job started with the first job's logger disabled.
    assert _LATE == [None, True]
    assert logging.Logger.manager.loggerDict["mushin_t_late"].disabled is False


@pytest.mark.parametrize("configure", [True, False])
def test_the_launch_configures_hydras_logging_as_it_composes_only_when_told(
    tmp_path, capsys, fresh_loggers, configure
):
    """``with_log_configuration`` reaches Hydra's multirun: with it, Hydra's
    logging is configured as the sweep's config is composed, before the
    sweeper runs, so ``hydra.verbose`` on Hydra's own logger prints Hydra's
    debug report of the composition (its installed plugins); without it,
    nothing is configured until the launcher configures its own, after
    composing, and no such report is printed."""
    _launch(
        {"x": 1},
        lambda cfg: None,
        tmp_path,
        overrides=["hydra.verbose=[hydra._internal.hydra]"],
        with_log_configuration=configure,
    )
    report = "Installed Hydra Plugins" in capsys.readouterr().out
    assert report is configure


# --- what a launch composes and passes on ---------------------------------------


@dataclasses.dataclass
class _Typed:
    """A structured config whose field takes only an int."""

    x: int = 1


@pytest.mark.parametrize(
    "config",
    [{"x": 5}, OmegaConf.create({"x": 5})],
    ids=["dict", "DictConfig"],
)
def test_a_launch_runs_a_config_that_is_not_a_dataclass(tmp_path, config):
    """A config given as a dict or a ``DictConfig`` (no dataclass, which the
    launch counts the fields of to warn of one emptied) launches, and its
    job reads its values, warning of nothing emptied."""
    seen = []
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        _launch(config, lambda cfg: seen.append(cfg.x), tmp_path)
    assert seen == [5]
    assert not [w for w in caught if "emptied" in str(w.message)]


def test_the_sweep_dir_reads_the_config_the_launchs_jobs_run_with(tmp_path):
    """`sweep_dir` and `launch`, given the same arguments, compose the same
    config: a dir naming the job name, ``hydra.runtime.version_base`` and a
    parameter names what each job reads there. Each argument reaches Hydra:
    the job name; the version_base (1.2 on Hydra 1.3, which Hydra then
    records over its own 1.3; Hydra 1.4 refuses one before 1.3 and warns of
    any, so there run()'s default); and ``to_dictconfig``, with which a
    dataclass is stored as a plain ``DictConfig`` of its values, so an int
    field takes text."""
    version_base = VERSION_BASE_DEFAULT if hydra_at_least_14() else "1.2"
    given = dict(version_base=version_base, to_dictconfig=True)
    read = "${hydra:job.name}/${hydra:runtime.version_base}/${x}"
    pinned = _sweep_dir(
        _Typed, ["x=abc", f"hydra.sweep.dir='{tmp_path.as_posix()}/{read}'"], **given
    )
    seen = []

    def task(cfg):
        hydra = HydraConfig.get()
        seen.append(f"{hydra.job.name}/{hydra.runtime.version_base}/{cfg.x}")

    _launch(
        _Typed,
        task,
        tmp_path,
        overrides=["x=abc", _dir_override(pinned)],
        **given,
    )
    assert [pinned] == [f"{tmp_path.as_posix()}/{s}" for s in seen]
    if not hydra_at_least_14():
        assert seen == [f"{_JOB_NAME}/1.2/abc"]


@pytest.mark.parametrize("emptied", [True, False])
def test_a_sweep_that_empties_its_dataclass_config_warns_naming_the_cause_and_fix(
    tmp_path, emptied
):
    """A sweep that empties the fields of its dataclass config, defined at
    run time (as cloudpickle before 3.0 does in the driver that unpickles
    it, which the submitit launchers use; stood in for here by the task),
    warns once it returns, from the caller's line: the cause, the issue,
    and the fix (upgrade cloudpickle, or ``run(to_dictconfig=True)``). A
    sweep that leaves the fields in place warns of nothing."""
    config = dataclasses.make_dataclass("Config", [("x", int, 1)])

    def task(cfg):
        if emptied:
            config.__dataclass_fields__.clear()

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        # Called here, not through `_launch`: the warning names this line.
        launch(
            config,
            task,
            overrides=[_dir_override(tmp_path / "sweep")],
            version_base=VERSION_BASE_DEFAULT,
            to_dictconfig=False,
            config_name=_CONFIG_NAME,
            job_name=_JOB_NAME,
            with_log_configuration=True,
        )
    shown = [w for w in caught if "emptied" in str(w.message)]
    if not emptied:
        assert shown == []
        return
    (warning,) = shown
    message = str(warning.message)
    for fact in [
        "emptied its dataclass config",
        "cloudpickle older than 3.0",
        "the submitit launchers",
        "dataclass defined at run time (make_config's, builds')",
        "https://github.com/cloudpipe/cloudpickle/issues/386",
        "Upgrade cloudpickle",
        "run(to_dictconfig=True)",
    ]:
        assert fact in message, fact
    assert warning.category is UserWarning
    # Attributed to the line that called the launch, in this file: neither
    # to `launch` itself nor to the test runner that called this test.
    assert warning.filename == __file__


# --- the sweep dir run() resolves before the launch ----------------------------------


@pytest.mark.parametrize("rule", ["installed Hydra's", "Hydra 1.4's"])
def test_the_sweep_dir_reads_the_mode_hydras_multirun_gives_its_launcher(
    monkeypatch, rule
):
    """A dir reading ``${hydra:mode}`` reads the mode of the config Hydra's
    multirun hands its sweeper and launcher, which make the sweep dir:
    MULTIRUN under Hydra 1.4's rule, whose multirun sets it, and None on
    Hydra 1.3, whose multirun leaves it unset. (Each job's own config holds
    None on either.) Hydra 1.4's rule is also switched on, on Hydra 1.3."""
    # Explicit on Hydra 1.3, where the switched-on rule would leave run()'s
    # default out; that default on Hydra 1.4, which warns of an explicit one.
    version_base = VERSION_BASE_DEFAULT if hydra_at_least_14() else "1.3"
    if rule == "Hydra 1.4's":
        monkeypatch.setattr(_hydra, "hydra_at_least_14", lambda: True)
    pinned = _sweep_dir(
        {"x": 1}, ["hydra.sweep.dir='runs/${hydra:mode}'"], version_base=version_base
    )
    mode = RunMode.MULTIRUN if _hydra.hydra_at_least_14() else None
    assert pinned == f"runs/{mode}"


def test_the_sweep_dir_reads_the_sweeps_overrides_unresolved():
    """A sweep whose fixed override hands each job its own output dir
    (``+out=${hydra:runtime.output_dir}``), which only the job resolves, has
    its sweep dir resolved all the same: its overrides are read as Hydra's
    multirun reads them, as their text, not resolved."""
    pinned = _sweep_dir(
        {"seed": 0},
        ["seed=0,1", "+out=${hydra:runtime.output_dir}", "hydra.sweep.dir=runs/x"],
    )
    assert pinned == "runs/x"


def _digest(task) -> str:
    return hashlib.md5(",".join(task).encode()).hexdigest()[:12]


#: A swept entry of ``hydra.overrides.task`` as the sweep dir reads it: its
#: key and a placeholder in place of its values, fixed across releases.
_SWEPT_ENTRY = "{key}=mushin-per-job-hydra_overrides_task-end"


def test_a_dir_hashing_the_sweeps_overrides_names_one_dir_however_the_grid_grows():
    """A working_dir that hashes the sweep's overrides (``${hydra:overrides.
    task}``) reads each swept entry as its key and a placeholder, none of
    its values, even where a value holds ``=`` (``'a=1'``): it names the
    same dir when the grid grows, so a resume of the grown grid finds the
    cells of the first run. The placeholder's text is part of the dir's
    name, so it is pinned here: changed, it moves every such dir, and a
    resume after the upgrade finds none of its cells."""
    OmegaConf.register_new_resolver("mushin_t_digest", _digest)
    try:
        dirs = [
            _sweep_dir(
                {"seed": 0, "tag": "x"},
                [
                    seeds,
                    tags,
                    "hydra.sweep.dir='runs/${mushin_t_digest:${hydra:overrides.task}}'",
                ],
            )
            for seeds, tags in [
                ("seed=0,1", "tag='a=1','b=2'"),
                ("seed=0,1,2", "tag='a=1','b=2','c=3'"),
            ]
        ]
    finally:
        OmegaConf.clear_resolver("mushin_t_digest")
    entries = [_SWEPT_ENTRY.format(key=key) for key in ("seed", "tag")]
    assert dirs == [f"runs/{_digest(entries)}"] * 2


@pytest.mark.config_group("mushin_t_grp")
def test_a_dir_reading_a_swept_groups_node_by_a_relative_path_names_the_group(
    restore_config_group,
):
    """A working_dir reading a field of the node a swept config group fills
    (``+mushin_t_grp=small,big``) by a relative path, which the dir's text
    does not name by its key, is refused naming the group: OmegaConf's
    error names the node it could not read a field of."""
    from hydra.core.config_store import ConfigStore

    store = ConfigStore.instance()
    store.store(group="mushin_t_grp", name="small", node={"width": 1})
    store.store(group="mushin_t_grp", name="big", node={"width": 2})
    with pytest.raises(UnresolvedSweepDir) as e:
        _sweep_dir(
            {"seed": 0},
            [
                "+mushin_t_grp=small,big",
                "hydra.sweep.dir='runs/${...mushin_t_grp.width}'",
            ],
        )
    assert e.value.per_job == ["mushin_t_grp"]


def _logging_state() -> dict:
    manager = logging.Logger.manager
    loggers = {"": logging.getLogger(), **manager.loggerDict}
    return {
        name: _state(logger)
        for name, logger in loggers.items()
        if isinstance(logger, logging.Logger)
    }


def test_resolving_the_sweep_dir_leaves_every_logger_as_it_found_it(fresh_loggers):
    """`sweep_dir` composes the sweep's config without configuring logging,
    though that config's logging sets loggers to DEBUG (one its
    ``hydra_logging`` names, one ``hydra.verbose`` names): once it returns,
    every logger is as it was, and any logger it made (a module Hydra
    imports on a process's first compose) is as new."""
    before = _logging_state()
    _sweep_dir(
        {"seed": 0},
        [
            "seed=0,1",
            "+hydra.hydra_logging.loggers.mushin_t_hydra.level=DEBUG",
            "hydra.verbose=[mushin_t_verbose]",
            "hydra.sweep.dir=runs/x",
        ],
    )
    after = _logging_state()
    made = after.keys() - before.keys()
    assert {name: after[name] for name in before} == before
    assert {name: after[name] for name in made} == dict.fromkeys(made, _NEW)


# --- subdir_depth, resolve_version_base, forget_config, yaml_config -----------------


@pytest.mark.parametrize(
    ("hydra", "depth"),
    [
        pytest.param(
            {
                "job": {"override_dirname": "opt=a/b"},
                "sweep": {"subdir": "${hydra.job.override_dirname}"},
            },
            2,
            id="resolved-value-holding-a-slash",
        ),
        pytest.param(
            {
                "job": {"override_dirname": "opt=a/b/.."},
                "sweep": {"subdir": "${hydra.job.override_dirname}"},
            },
            1,
            id="resolved-value-holding-dotdot",
        ),
        pytest.param({"sweep": {"subdir": "a_${a}/b_${b}"}}, 2, id="unresolved-nested"),
        pytest.param({"sweep": {"subdir": "job_${a}"}}, 1, id="unresolved-flat"),
        pytest.param({"sweep": {"dir": "s"}}, 1, id="no-subdir"),
        pytest.param({}, 1, id="no-sweep"),
    ],
)
def test_the_subdir_depth_counts_the_resolved_subdir_else_its_text_else_one(
    hydra, depth
):
    """How many levels below the sweep root a job's dir sits: counted on
    ``hydra.sweep.subdir`` resolved where the config resolves it (a running
    job's: an override_dirname whose swept value holds ``/`` is two levels,
    though its text is one, and one whose value is ``a/b/..`` one level, as
    the file system folds the ``..``), on its text where it does not (a
    launched job's record, which cannot resolve the job's own keys), and
    Hydra's default, 1, where there is no subdir at all."""
    cfg = OmegaConf.create({"hydra": hydra})
    assert subdir_depth(cfg.hydra) == depth


def test_on_hydra_14_an_explicit_version_base_reaches_hydra_and_none_does_not(
    monkeypatch,
):
    """Under Hydra 1.4's rule, an explicit ``version_base`` is passed as
    given (Hydra warns of it, or refuses one it no longer supports, which
    is the caller's to see), while None and run()'s default are left out:
    1.4 deprecates the parameter and warns whenever it is given."""
    monkeypatch.setattr(_hydra, "hydra_at_least_14", lambda: True)
    assert resolve_version_base("1.3") == "1.3"
    assert resolve_version_base(None) is NotSet
    assert resolve_version_base(VERSION_BASE_DEFAULT) is NotSet


@pytest.mark.config_group("mushin_t_forget.yaml")
def test_forget_config_drops_a_config_named_with_or_without_its_suffix(
    restore_config_group,
):
    """`forget_config` drops a top-level config from Hydra's ConfigStore,
    which keys it as ``<name>.yaml``, whether it is named with that suffix
    or without."""
    from hydra.core.config_store import ConfigStore

    repo = ConfigStore.instance().repo
    for name in ["mushin_t_forget", "mushin_t_forget.yaml"]:
        ConfigStore.instance().store(name="mushin_t_forget", node={"a": 1})
        assert "mushin_t_forget.yaml" in repo
        forget_config(name)
        assert "mushin_t_forget.yaml" not in repo, name


def test_a_yaml_read_passes_a_node_limit_that_keeps_omegaconfs_alias_check(
    monkeypatch,
):
    """On an OmegaConf that limits the nodes a YAML read expands to (2.4.1
    on), mushin reads a sweep's file under a limit of its own, a number:
    None would lift the limit, and OmegaConf applies its alias-expansion
    check only under one, so a file of aliases expanding past any size
    would be read. A limit the user set
    (``OMEGACONF_MAX_YAML_EXPANDED_NODES``) is left to OmegaConf.
    OmegaConf 2.4.1's loader, which ``OmegaConf.load`` parses with there
    and mushin parses with, is stood in for, so this runs on any version."""
    from omegaconf import omegaconf

    given = []
    # 2.4.1's own, or 2.3's (which ``omegaconf.omegaconf`` does not hold).
    installed = (
        getattr(omegaconf, "get_yaml_loader", None)
        or _hydra.omegaconf_yaml_loader_factory()
    )

    def get_yaml_loader(**kwargs):
        given.append(kwargs)
        return installed()

    monkeypatch.setattr(_hydra, "_load_takes_node_limit", lambda: True)
    monkeypatch.setattr(omegaconf, "get_yaml_loader", get_yaml_loader, raising=False)
    monkeypatch.delenv(NODE_LIMIT_ENV, raising=False)
    assert yaml_config(b"a: 1\n", "x.yaml") == {"a": 1}
    monkeypatch.setenv(NODE_LIMIT_ENV, "50000")
    assert yaml_config(b"a: 1\n", "x.yaml") == {"a": 1}
    assert isinstance(YAML_READ_NODE_LIMIT, int)
    assert given == [{"max_yaml_expanded_nodes": YAML_READ_NODE_LIMIT}, {}]
