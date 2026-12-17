# Copyright 2023, MASSACHUSETTS INSTITUTE OF TECHNOLOGY
# SPDX-License-Identifier: MIT
"""The one place mushin depends on how a given Hydra, OmegaConf or hydra-zen
behaves inside, rather than on their public API.

mushin reaches past those libraries' public surface in a few places, and their
releases have broken it there: hydra-core 1.3.6 and 1.3.7 with hydra-zen
0.17.0 (pyproject.toml's floors), and hydra-core 1.4 with the omegaconf 2.4.1
it requires. Each such use is either here, as a helper whose behaviour
across versions is tested, or listed in ``tests/test_upstream_internals.py``
with the reason it stays where it is, so the next upstream release has one
list to check.

That includes what mushin took from hydra-zen and now does itself
(`mushin._zen` holds the rest): the launch (`launch`), ``instantiate``, and
the two fixes hydra-zen's import applied to Hydra and OmegaConf
(`patch_yaml_loader_for_paths`, `patch_hydra_main_parser`). It also reads
what a caller may still pass from hydra-zen (its ``zen``, its ``_NotSet``).

And it is where mushin reads the Hydra job a process runs (`job_context`):
its number, id, group choices, mode and directories. That is public API,
but one place to read it from is one place for a runner of mushin's own to
fill later.

Imports nothing heavy at module level: `import mushin` loads it.
"""

from __future__ import annotations

import contextlib
import functools
import os
import threading
from typing import TYPE_CHECKING, Any, NamedTuple

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Iterator, Sequence

#: Hydra's basic sweeper, as a config's ``hydra.sweeper._target_`` names it.
#: mushin models the way it writes each job's overrides, and counts its grid.
BASIC_SWEEPER = "hydra._internal.core_plugins.basic_sweeper.BasicSweeper"

#: The sweepers that pick each next job from the results of the last (Hydra's
#: Optuna, Nevergrad and Ax plugins), as a config's ``hydra.sweeper._target_``
#: names each, with the name ``hydra/sweeper=`` chooses it by. Each reads one
#: number back from each job, where a mushin task returns a dict of metrics,
#: and the jobs it picks form no grid: `launch` refuses them before any job
#: runs (`refuse_adaptive_sweeper`).
ADAPTIVE_SWEEPERS = {
    "hydra_plugins.hydra_optuna_sweeper.optuna_sweeper.OptunaSweeper": "optuna",
    "hydra_plugins.hydra_nevergrad_sweeper.nevergrad_sweeper.NevergradSweeper": (
        "nevergrad"
    ),
    "hydra_plugins.hydra_ax_sweeper.ax_sweeper.AxSweeper": "ax",
}


@functools.cache
def hydra_at_least_14() -> bool:
    """Whether the installed hydra-core is 1.4 or later (pre-releases
    included). A version check rather than feature detection: what changes at
    1.4 is a policy (``version_base`` is deprecated, a ConfigStore name stored
    twice warns), not one API to probe, and Hydra 1.5 keeps the policy while
    renaming the warning class."""
    import re

    import hydra

    major, minor = (int(n) for n in re.findall(r"\d+", hydra.__version__)[:2])
    return (major, minor) >= (1, 4)


def job_return_value(job: Any) -> Any:
    """What a Hydra ``JobReturn`` holds, read without its ``return_value``
    property, which re-raises a failed job's exception: the task's return, or
    the exception a failed job stored. ``_return_value`` is private, and None
    on a JobReturn that holds neither."""
    return getattr(job, "_return_value", None)


class JobContext:
    """The Hydra job this process runs, as mushin reads it at job time: its
    number, id and config-group choices, the run mode, and its directories.

    Every read mushin makes of the running job goes through `job_context`,
    which builds this from Hydra's ``HydraConfig``. That keeps the reads in
    one place, so a runner of mushin's own can fill the context later without
    touching its readers (the Hydra inventory's step 1,
    ``docs/superpowers/specs/2026-12-03-hydra-inventory.md``).

    Each property reads the ``hydra`` node when asked, not when the context
    is built: a single run's ``job.num`` is MISSING, and its readers each
    decide what that means. A property that returns None says the job has
    no such value; one that raises passes on what Hydra raised.
    """

    __slots__ = ("_hydra",)

    def __init__(self, hydra: Any) -> None:
        self._hydra = hydra

    @property
    def num(self) -> int | None:
        """``hydra.job.num``, the job's index in its sweep; None in a single
        run (whose job has no number) or where it is unreadable."""
        try:
            num = self._hydra.job.num
        except Exception:  # noqa: BLE001 - MISSING in a single run
            return None
        return num if type(num) is int else None

    @property
    def overrides(self) -> list[str] | None:
        """``hydra.overrides.task``, the job's own overrides as its sweeper
        wrote them; None where they are not a list of strings.

        Read without resolving them, as a job's snapshot is
        (`job_override_texts`): an element is a string OmegaConf takes for
        an interpolation, which iterating the list resolves, so an override
        reading a credential (``token=${oc.env:TOKEN}``) gave its value, and
        the cell's status record saved it."""
        from omegaconf import ListConfig, OmegaConf

        try:
            task = self._hydra.overrides.task
            texts = (
                OmegaConf.to_container(task, resolve=False)
                if isinstance(task, ListConfig)
                else list(task)
            )
        except Exception:  # noqa: BLE001 - none recorded: none
            return None
        return texts if all(isinstance(t, str) for t in texts) else None

    @property
    def id(self) -> str | None:
        """``hydra.job.id``, None unless a non-empty string. A submitit
        launcher sets it to the scheduler's job id (an array task's is
        ``<array>_<task>``); other launchers set an id of their own."""
        try:
            value = self._hydra.job.id
        except Exception:  # noqa: BLE001 - no job id
            return None
        return value if isinstance(value, str) and value else None

    @property
    def choices(self) -> dict | None:
        """``hydra.runtime.choices``, the option chosen in each config group,
        as a dict; None where Hydra records none."""
        from ._hydra_yaml import hydra_choices

        return hydra_choices(self._hydra)

    @property
    def multirun(self) -> bool:
        """Whether the job is one of a multirun: ``hydra.mode`` says so, or
        the job has a number (`num`). Hydra 1.4's multirun sets the mode;
        1.3's leaves it None in a sweep that composes its config itself, as
        mushin's launch does, and numbers each job all the same, while a
        single run's job has no number."""
        from hydra.types import RunMode

        try:
            mode = self._hydra.mode
        except Exception:  # noqa: BLE001 - no mode recorded
            mode = None
        return mode == RunMode.MULTIRUN or self.num is not None

    @property
    def original_cwd(self) -> Any:
        """``hydra.runtime.cwd``, the directory the app was launched from, as
        Hydra records it (``hydra.utils.get_original_cwd`` reads the same);
        what reading it raises propagates."""
        return self._hydra.runtime.cwd

    @property
    def output_dir(self) -> Any:
        """``hydra.runtime.output_dir``, the job's own directory. Not always
        the process cwd: from ``version_base`` 1.2, Hydra no longer chdirs
        into it."""
        return self._hydra.runtime.output_dir

    @property
    def output_subdir(self) -> Any:
        """``hydra.output_subdir``, the folder under `output_dir` that holds
        the job's ``.hydra/`` snapshot; None when it writes none."""
        return self._hydra.output_subdir

    @property
    def name(self) -> Any:
        """``hydra.job.name``."""
        return self._hydra.job.name

    @property
    def subdir_depth(self) -> int:
        """How many levels below the sweep root the job's dir is
        (`subdir_depth`)."""
        return subdir_depth(self._hydra)


def job_context() -> JobContext | None:
    """The Hydra job this process runs (`JobContext`), or None outside one:
    a task called directly, or the driver between jobs.

    Reads ``HydraConfig`` when called, imported here rather than at module
    level so tests that swap it out on ``hydra.core.hydra_config`` are seen."""
    from hydra.core.hydra_config import HydraConfig

    if not HydraConfig.initialized():
        return None
    return JobContext(HydraConfig.get())


def job_snapshot(task_cfg: Any) -> tuple[Any, dict[str, str]] | None:
    """The snapshot Hydra's ``run_job`` wrote for the job this process runs,
    whose task config is ``task_cfg`` (the config ``run_job`` passed the
    task): the job's ``hydra.output_subdir``, the folder below its dir that
    holds it, and the text of each file by what it holds (``config``,
    ``hydra``, ``overrides``), made as ``run_job``'s ``_save_config`` makes
    them on Hydra 1.3 and 1.4: ``OmegaConf.to_yaml`` of the task config, of
    the installed HydraConfig (on 1.4 with its ``hydra.job.env_set``
    resolved, as ``run_job`` leaves it installed) and of its
    ``hydra.overrides.task``. None outside a Hydra job, or where
    ``hydra.output_subdir`` is None: the job wrote no snapshot.

    Read from the installed HydraConfig, as `job_context` reads the job:
    the snapshot is its config as written."""
    from hydra.core.hydra_config import HydraConfig
    from omegaconf import OmegaConf

    hydra_cfg = HydraConfig.instance().cfg
    if hydra_cfg is None or hydra_cfg.hydra.output_subdir is None:
        return None
    return (
        hydra_cfg.hydra.output_subdir,
        {
            "config": OmegaConf.to_yaml(task_cfg),
            "hydra": OmegaConf.to_yaml(hydra_cfg),
            "overrides": OmegaConf.to_yaml(hydra_cfg.hydra.overrides.task),
        },
    )


@contextlib.contextmanager
def read_as_job(cfg: Any, record: Any = None) -> Iterator[Any]:
    """``cfg``, a job's config, as a reader outside that job reads it (the
    driver, a reload, `show`): each ``${hydra:...}`` in it reads the job's
    own HydraConfig, as ``record`` holds it, the job's ``hydra.yaml`` as
    `_hydra_yaml.load_hydra_record` reads it (a parsed tree, or a config),
    so the reader resolves a node as its job did (its own dir for
    ``${hydra:runtime.output_dir}``); with ``record`` None, it fails to
    resolve, as in a process outside any job. Yields ``cfg`` itself where
    nothing in it calls Hydra's ``hydra`` resolver, else a copy that calls
    `_JOB_HYDRA_RESOLVER` in its place (`_hydra_calls_renamed`), registered
    while this lasts. ``cfg`` itself is left as it was.

    For a reader of a job's config the job's HydraConfig is not the
    process's: none in the driver or a reload, and inside a ``@hydra.main``
    app's body the app's own, against which a node named its cell by the
    app's output dir (#450). Where the record of the value the job received
    is lost, its snapshot is the only witness of it (#465). The process's
    HydraConfig is neither read nor set: this read swapped it once, and a
    job running in another thread meanwhile (a sweep in one thread, `show`
    polling it from another) read the reader's record, or none, as its own
    context (`job_context`), and its config's ``${hydra:...}`` too. A
    ``${hydra:...}`` whose resolver name is itself an interpolation
    (``${${name}:x}``) is not renamed, and reads the process's; so does a
    resolver of the caller's own that reads ``HydraConfig``. A node of the
    record that is itself an interpolation resolves in the reader: a
    ``${hydra:...}`` there reads the record, as the job's HydraConfig read
    itself, and any other (``${now:...}`` in ``hydra.run.dir``) resolves as
    it would anywhere, as does any interpolation of the job's config the
    reader resolves (``${oc.env:...}``). A string that writes a container
    out as its text holds the copy's name for a call in it: a value read
    from the copy goes through `as_job_wrote`, which names it ``hydra``
    again, as the job wrote it."""
    renamed = _hydra_calls_renamed(cfg)
    if renamed is None:
        yield cfg
        return
    _hold_job_hydra_resolver()
    outer = getattr(_job_hydra_reads, "held", None)
    _job_hydra_reads.held = _Held(record)
    try:
        yield renamed
    finally:
        _job_hydra_reads.held = outer
        _release_job_hydra_resolver()


#: The resolver `read_as_job`'s copy of a job's config calls in place of
#: Hydra's ``hydra`` resolver, registered while a read holds it. A name no
#: config holds: Hydra registers its own resolvers without a namespace.
_JOB_HYDRA_RESOLVER = "mushin.job_hydra"


class _Held:
    """The record a `read_as_job` holds for `_job_hydra`, with its config
    made from it once, at its first ``${hydra:...}``."""

    __slots__ = ("cfg", "record")

    def __init__(self, record: Any) -> None:
        self.record = record
        self.cfg: Any = None


#: The record of the `read_as_job` this thread is inside, as ``held``: one
#: per thread, so a read in one thread never gives another thread's read its
#: record. A read holds no ``await``, so no other task of an event loop
#: reads in its thread while it lasts.
_job_hydra_reads = threading.local()


def _job_hydra(path: str) -> Any:
    """The resolver of `_JOB_HYDRA_RESOLVER`: Hydra's own ``hydra``
    resolver (``OmegaConf.select(HydraConfig.get(), path)``,
    ``hydra/core/utils.py``'s ``setup_globals``), reading the record the
    `read_as_job` it is called in holds, and raising where it holds none,
    as Hydra's does where no HydraConfig is set. At module level, so that it
    pickles by reference while registered, as `_no_text` does."""
    from omegaconf import OmegaConf

    held = getattr(_job_hydra_reads, "held", None)
    if held is None or held.record is None:
        raise ValueError("HydraConfig was not set")
    if held.cfg is None:
        record = OmegaConf.create(held.record)
        # A call in the record itself (`hydra.run.dir:
        # ${hydra:runtime.cwd}/runs`) reads the record too, as the job's
        # HydraConfig read itself; left as Hydra's, it read the process's.
        held.cfg = _hydra_calls_renamed(record) or record
    return OmegaConf.select(held.cfg.hydra, path)


#: How many `read_as_job` reads hold `_JOB_HYDRA_RESOLVER` now, and the lock
#: under which a read registers and clears it, as for `_MARK_RESOLVER`.
_job_hydra_holders = 0
_JOB_HYDRA_LOCK = threading.Lock()


def _hold_job_hydra_resolver() -> None:
    """Register `_JOB_HYDRA_RESOLVER` unless a read holds it already, and
    count this read among its holders."""
    global _job_hydra_holders
    with _JOB_HYDRA_LOCK:
        if not _job_hydra_holders:
            _register_resolver(_JOB_HYDRA_RESOLVER, _job_hydra)
        _job_hydra_holders += 1


def _release_job_hydra_resolver() -> None:
    """Count this read out of `_JOB_HYDRA_RESOLVER`'s holders, and clear it
    once none is left."""
    global _job_hydra_holders
    from omegaconf import OmegaConf

    with _JOB_HYDRA_LOCK:
        _job_hydra_holders -= 1
        if not _job_hydra_holders:
            OmegaConf.clear_resolver(_JOB_HYDRA_RESOLVER)


def _hydra_calls_renamed(cfg: Any) -> Any:
    """A copy of the config ``cfg`` in which each call of Hydra's ``hydra``
    resolver calls `_JOB_HYDRA_RESOLVER` instead, with the same arguments,
    or None where ``cfg`` holds none (`_renamed_hydra_calls`). Copied whole,
    as a node may read another (``${paths.out}``) that calls it, with its
    types and flags; each string written back in place of its own, under
    its container's ``read_write``."""
    import copy

    from omegaconf import OmegaConf, read_write

    if not OmegaConf.is_config(cfg):
        return None
    raw = OmegaConf.to_container(cfg, resolve=False)
    found: list[tuple[list[Any], str]] = []
    stack: list[tuple[list[Any], Any]] = [([], raw)]
    while stack:
        path, node = stack.pop()
        items = node.items() if isinstance(node, dict) else enumerate(node)
        for key, value in items:
            # A tuple too: OmegaConf 2.4's TupleConfig gives one back.
            if isinstance(value, (dict, list, tuple)):
                stack.append(([*path, key], value))
            elif isinstance(value, str):
                renamed = _renamed_hydra_calls(value)
                if renamed is not None:
                    found.append(([*path, key], renamed))
    if not found:
        return None
    job = copy.deepcopy(cfg)
    for path, text in found:
        parent = job
        for key in path[:-1]:
            parent = parent[key]
        with read_write(parent):
            _set_resolved(parent, path[-1], text)
    return job


@functools.lru_cache(maxsize=4096)
def _renamed_hydra_calls(text: str) -> str | None:
    """``text``, a string a config holds, with the name of each call of
    Hydra's ``hydra`` resolver in it (``${hydra:runtime.output_dir}``, one
    nested in another's argument too) written `_JOB_HYDRA_RESOLVER`; None
    where it calls none, or does not parse (resolving it fails as it
    would). Found by OmegaConf's own parser, as OmegaConf reads the string
    when it resolves it, so an escaped ``\\${hydra:x}``, which is text, is
    left as it is, and a call written with spaces (``${ hydra : x}``) is
    found."""
    if "${" not in text or "hydra" not in text:
        return None
    from omegaconf.errors import GrammarParseError
    from omegaconf.grammar.gen.OmegaConfGrammarParser import OmegaConfGrammarParser
    from omegaconf.grammar_parser import parse

    try:
        tree = parse(text)
    except GrammarParseError:
        return None
    spans = []
    stack = [tree]
    while stack:
        node = stack.pop()
        if (
            isinstance(node, OmegaConfGrammarParser.ResolverNameContext)
            and not node.interpolation()
            and node.getText() == "hydra"
        ):
            spans.append((node.start.start, node.stop.stop))
        stack.extend(getattr(node, "children", None) or [])
    if not spans:
        return None
    # From the end, so each span's offsets still hold when it is replaced.
    for start, stop in sorted(spans, reverse=True):
        text = text[:start] + _JOB_HYDRA_RESOLVER + text[stop + 1 :]
    return text


#: A call `_renamed_hydra_calls` renamed, as text: the name between the
#: ``${`` and the ``:`` that OmegaConf's grammar lets spaces surround.
_RENAMED_CALL = r"(\$\{\s*)" + _JOB_HYDRA_RESOLVER.replace(".", r"\.") + r"(\s*:)"


def as_job_wrote(value: Any) -> Any:
    """``value``, read from `read_as_job`'s copy of a job's config and
    resolved, as its job resolved it: each call of `_JOB_HYDRA_RESOLVER` a
    string of it holds named ``hydra`` again, in a dict, list or tuple too.
    A string holds one where it wrote a container out as its text, which
    OmegaConf writes as the container holds it, its calls unresolved
    (``label: '<${paths}>'`` with ``paths: {out: ${hydra:job.num}}`` is
    ``<{'out': '${hydra:job.num}'}>`` in its job), so a reader of the copy
    read the name the copy gives the call. No config holds that name
    (`_JOB_HYDRA_RESOLVER`), so a call of it in such a string is one the
    copy renamed."""
    if isinstance(value, str):
        if _JOB_HYDRA_RESOLVER not in value:
            return value
        import re

        return re.sub(_RENAMED_CALL, r"\1hydra\2", value)
    if isinstance(value, dict):
        return {key: as_job_wrote(item) for key, item in value.items()}
    if isinstance(value, list):
        return [as_job_wrote(item) for item in value]
    if isinstance(value, tuple):
        return tuple(as_job_wrote(item) for item in value)
    return value


def subdir_depth(hydra: Any) -> int:
    """How many levels below the sweep root ``hydra.sweep.subdir`` puts a
    job's dir, for the ``hydra`` node of a running job (`JobContext`) or of a
    launched job's record: 1 for Hydra's default (``${hydra.job.num}``), 2
    for ``a_${a}/b_${b}``.

    Counted on the resolved subdir when the config resolves it: a running
    job's live config does, while a launched job's detached config cannot
    resolve the job's own keys (``${a}``), so there the unresolved text is
    counted instead. Climbing from a job dir needs no read of
    ``hydra.sweep.dir``, whose default holds a ``${now:...}``.

    The resolved subdir is counted as the file system resolves it, each
    ``..`` taking back the part before it: a swept value ``a/b/..`` under
    ``${hydra:job.override_dirname}`` puts its job one level down, not three,
    and counted as written, a job climbed past its sweep root."""
    from pathlib import Path

    try:
        return max(len(Path(os.path.normpath(str(hydra.sweep.subdir))).parts), 1)
    except Exception:  # noqa: BLE001 - not resolvable here: count the text
        pass
    try:
        from omegaconf import OmegaConf

        raw = OmegaConf.to_container(hydra.sweep, resolve=False)["subdir"]
        return max(len(Path(str(raw)).parts), 1)
    except Exception:  # noqa: BLE001 - no subdir at all: Hydra's default
        return 1


def zen_resolves(task: Any) -> bool:
    """Whether ``task`` is a wrapper that resolves the job's config in place
    before calling, so the job's config holds the values its task ran with:
    mushin's ``zen`` (its ``resolve_pre_call``, True by default), or
    hydra-zen's (its private ``Zen._resolve``), which a caller may pass as
    ``task_fn_wrapper``, and which a runner pickled by an earlier mushin
    holds (`mushin.collect` reads one). A wrapper with neither (a raw task,
    ``task_fn_wrapper=None``) counts as one that may not, which is the
    cautious reading."""
    resolves = getattr(task, "resolve_pre_call", None)
    if resolves is None:
        resolves = getattr(task, "_resolve", False)
    return resolves is True


def instantiate(config: Any, *args: Any, **kwargs: Any) -> Any:
    """``hydra.utils.instantiate(config, *args, **kwargs)``, as hydra-zen's
    ``instantiate`` called it for mushin (``zen`` instantiates each config
    field a task takes through it, and `mushin.llm` each system config).

    A dataclass config (a type or an instance, as ``builds`` makes) becomes
    a structured config that may hold any object: Hydra 1.4 stopped allowing
    objects in one by default (hydra-zen#911). So does a plain dict or list,
    as Hydra 1.3 built one: Hydra 1.4 refuses one holding an object (a
    function, an instance) the way it refuses such a dataclass, so a task
    whose default is a list of functions ran on 1.3 and failed on 1.4. Each
    ``_target_`` in it given as an object is first written as its import
    path, as both Hydras write it before they build the config
    (`_targets_as_paths`): built as it is, a dataclass target would become a
    config itself, not a callable. On Hydra 1.4, which checks
    each target against an execution whitelist and warns of one
    instantiated under none (Hydra 1.5 refuses it), the whitelist active
    here (``hydra.utils.execution_whitelist``; in a job, the one the caller
    of ``run()`` made active) decides when there is one; otherwise the
    checks are off, since the config is the caller's own code, as hydra-zen
    treats it (hydra-zen#892). A caller's own ``_execution_whitelist_`` is
    passed on as given. Hydra 1.3 has no whitelist, and applies its own
    rules either way."""
    import dataclasses

    import hydra.utils

    unchecked = getattr(hydra.utils, "UNSAFE_DISABLE_EXECUTION_CHECKS", None)
    if (
        unchecked is not None
        and "_execution_whitelist_" not in kwargs
        and not _execution_whitelist_active()
    ):
        kwargs["_execution_whitelist_"] = unchecked
    if dataclasses.is_dataclass(config):
        from omegaconf import OmegaConf

        config = OmegaConf.structured(config, flags={"allow_objects": True})
    elif isinstance(config, (dict, list)):
        from omegaconf import OmegaConf

        config = OmegaConf.create(
            _targets_as_paths(config), flags={"allow_objects": True}
        )
    return hydra.utils.instantiate(config, *args, **kwargs)


def _targets_as_paths(value: Any) -> Any:
    """``value``, a plain dict or list, with each ``_target_`` in a plain
    dict, at any depth through plain dicts and lists, that is a callable
    written as its import path (``module.qualname``), and every other value
    as it is.

    Hydra 1.3 and 1.4 rewrite a plain container's targets this way before
    they build the container into a config (``_convert_target_to_string``),
    and `instantiate` now builds the config itself, allowing objects, so it
    rewrites them first: a dataclass target, built into a config as it is,
    becomes a structured node, and Hydra refuses it as no callable. A
    dataclass instance in the container is a config of its own, which
    neither Hydra looks into here, so neither does this."""
    if isinstance(value, dict):
        return {
            key: (
                f"{item.__module__}.{item.__qualname__}"
                if key == "_target_" and callable(item)
                else _targets_as_paths(item)
            )
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [_targets_as_paths(item) for item in value]
    return value


def resolve_in_place(cfg: Any) -> None:
    """Resolve every interpolation in ``cfg`` in place, as
    ``OmegaConf.resolve(cfg)`` does (`mushin._zen.Zen` applies it to a job's
    config before the task reads it), but writing each resolved string back
    as text: escaped (`as_config_text`) where it holds ``${``, which
    OmegaConf would otherwise read again as an interpolation.

    ``OmegaConf.resolve`` writes ``\\${base}`` back as ``${base}``, a live
    interpolation, so the task read ``base``'s value where OmegaConf
    documents the literal text (and a plain Hydra task reads it), and one
    node reading another resolved before it read it resolved twice. A
    string a resolver returns holding ``${`` is text as well. So is one
    that is ``'???'`` (an ``${oc.env:NOTE}`` whose variable holds it),
    which OmegaConf 2.3's lazy read hands a plain Hydra task, but which
    ``OmegaConf.resolve`` writes back as its marker of a missing value, so
    every cell failed reading it (`_missing_as_text`); OmegaConf 2.4.1 reads
    any such value as missing, its lazy read too, and this raises its error
    as ``resolve`` does. Each node is
    resolved once, in order, where it sits, as OmegaConf does: a node
    interpolation (``${model}``) after the node it names, then copied in,
    and a value that interpolates to a missing one (``b: ${a}`` where ``a:
    ???``) is left missing on an OmegaConf whose ``resolve`` leaves it so
    (2.2 and 2.3), and raises its error where ``resolve`` raises it (2.4.1;
    `_resolve_refuses_a_missing_interpolation`). Hydra 1.3's ``instantiate`` itself still unescapes, as it
    resolves with ``OmegaConf.resolve``, and Hydra 1.4's does under
    ``_isolate_: true`` (`tests/test_upstream_internals.py` pins both).

    A string interpolation of a whole dict or list (``x${c}y``) gives the
    text ``OmegaConf.resolve`` gives: OmegaConf writes the node out as it
    stands, and a node in it resolved before as the text it resolved to,
    ``${`` and all, not as that text's escape (#452). So a string that
    resolves to text holding ``${`` is written back escaped only once every
    node is resolved, and until then behind a mark (`_TextMarks`), which a
    dict's text can be told by, as the escape cannot."""
    from omegaconf import OmegaConf

    marks = _TextMarks()
    roots = [cfg]
    try:
        _resolve_nodes(cfg, marks, roots)
    finally:
        # Even where a node failed to resolve: the config then holds the
        # escaped text, which reads without the mark's resolver.
        if marks.texts:
            try:
                for root in roots:
                    marks.remove(root, OmegaConf.to_container(root, resolve=False))
            finally:
                _release_mark_resolver()


def _resolve_nodes(cfg: Any, marks: _TextMarks, roots: list[Any]) -> None:
    """`resolve_in_place`'s walk of ``cfg``, writing a string that holds
    ``${`` back marked (`_TextMarks.text`), and adding each node an
    interpolation names to ``roots``: it may stand outside ``cfg`` (a
    resolver's own), and holds marks too."""
    from omegaconf import OmegaConf
    from omegaconf.errors import InterpolationToMissingValueError

    # Depth first, in key order, as OmegaConf resolves: a resolver that
    # gives a new value on each call (`${now:...}`, a counter) gives each
    # node the value OmegaConf.resolve would.
    keys = list(cfg.keys()) if OmegaConf.is_dict(cfg) else range(len(cfg))
    for key in keys:
        if OmegaConf.is_interpolation(cfg, key):
            try:
                value = cfg[key]
            except InterpolationToMissingValueError:
                if _resolve_refuses_a_missing_interpolation():
                    raise
                _set_resolved(cfg, key, "???")
                continue
            if OmegaConf.is_config(value):
                # Resolved where it sits first, as OmegaConf does, then
                # copied in (assigning a node copies it).
                roots.append(value)
                _resolve_nodes(value, marks, roots)
                _set_resolved(cfg, key, value)
            else:
                _set_resolved(cfg, key, marks.text(value))
        elif not OmegaConf.is_missing(cfg, key):
            child = cfg[key]
            if OmegaConf.is_config(child):
                _resolve_nodes(child, marks, roots)


#: The resolver of every `_TextMarks` mark, registered while a
#: `resolve_in_place` call holds a mark.
_MARK_RESOLVER = "mushin.text"


def _no_text() -> str:
    """The resolver of a `_TextMarks` mark. At module level, so that it
    pickles by reference while registered: Hydra's joblib launcher pickles
    OmegaConf's resolvers to its workers."""
    return ""


class _TextMarks:
    """The marks one `resolve_in_place` call writes a string back behind
    while it resolves the rest: a string that resolved to text holding
    ``${``, or to ``'???'``, is held as `mark` and then its escaped text
    (`as_config_text`).

    A node read alone (``${c.k}``, ``pre-${c.k}``, a resolver's argument)
    reads the text: the mark resolves to none and the escape to the text.
    A dict or list a string interpolation writes out (``x${c}y``) holds
    each of its strings as written, though: its escape, which no reading
    could tell from a string the config holds escaped itself, but its mark
    can be told, and is taken out there (`text`).

    A resolver handed a node that holds a mark (``${digest:${c}}``, whose
    resolver hashes ``str(c)``) sees it, so the mark is the same on every
    call (`mark`): the same config gives such a resolver the same text each
    time it is resolved. Its resolver is registered at a call's first mark
    and cleared when the last call that marked a string ends
    (`_hold_mark_resolver`): OmegaConf's resolvers are the process's, which
    mushin leaves as it found them, and a call in another thread (Hydra's
    joblib launcher may run jobs in threads) or a resolver's own (one may
    call ``zen``) may still hold marks when one call ends."""

    #: What each string that resolved to text holding ``${`` starts with
    #: until every node is resolved.
    mark = "${" + _MARK_RESOLVER + ":}"

    def __init__(self) -> None:
        #: Each marked string as a dict's text holds it (its ``repr``), and
        #: the text it stands for, as that holds it.
        self.texts: dict[str, str] = {}

    def text(self, value: Any) -> Any:
        """``value`` as `resolve_in_place` writes it back until every node
        is resolved: a string that holds ``${``, or is ``'???'``, marked,
        each marked string a dict's text in it holds put back as the text
        it stands for; any other value as it is."""
        import re

        if as_config_text(value) is value:
            return value
        if self.texts and self.mark in value:
            # Longest first: one marked string's repr may end another's.
            held = sorted(self.texts, key=len, reverse=True)
            value = re.sub(
                "|".join(map(re.escape, held)), lambda m: self.texts[m[0]], value
            )
        marked = self.mark + as_config_text(value)
        # Held from the first mark, and released by `resolve_in_place` only
        # where `texts` holds one: so nothing may fail between the two.
        if not self.texts:
            _hold_mark_resolver()
        self.texts[repr(marked)] = repr(value)
        return marked

    def remove(self, node: Any, raw: Any) -> None:
        """Write each marked string in ``node`` back as the escaped text it
        holds; ``raw`` is ``node`` as ``OmegaConf.to_container(node,
        resolve=False)`` gives it, which resolves nothing, so a node a
        failed call left unresolved stays so."""
        from omegaconf import OmegaConf

        keys = list(node.keys()) if OmegaConf.is_dict(node) else range(len(node))
        for key in keys:
            held = raw[key]
            if isinstance(held, str) and held.startswith(self.mark):
                _set_resolved(node, key, held[len(self.mark) :])
            elif isinstance(held, (dict, list, tuple)):
                self.remove(node[key], held)


#: How many `resolve_in_place` calls hold `_MARK_RESOLVER` now (each from
#: its first mark to its end), and the lock under which a call registers
#: and clears it: calls in several threads share it.
_mark_resolver_holders = 0
_MARK_RESOLVER_LOCK = threading.Lock()


def _hold_mark_resolver() -> None:
    """Register `_MARK_RESOLVER` unless a call holds it already, and count
    this call among its holders."""
    global _mark_resolver_holders
    with _MARK_RESOLVER_LOCK:
        if not _mark_resolver_holders:
            _register_resolver(_MARK_RESOLVER, _no_text)
        _mark_resolver_holders += 1


def _release_mark_resolver() -> None:
    """Count this call out of `_MARK_RESOLVER`'s holders, and clear it once
    none is left."""
    global _mark_resolver_holders
    from omegaconf import OmegaConf

    with _MARK_RESOLVER_LOCK:
        _mark_resolver_holders -= 1
        if not _mark_resolver_holders:
            OmegaConf.clear_resolver(_MARK_RESOLVER)


def _register_resolver(name: str, resolver: Callable[..., Any]) -> None:
    """``OmegaConf.register_resolver``, by the name the installed OmegaConf
    gives it: before 2.4.1, ``register_resolver`` is 2.0's, deprecated since
    2.1 for ``register_new_resolver``, which 2.4.1 deprecates in turn for a
    new ``register_resolver``."""
    import inspect

    from omegaconf import OmegaConf

    register = OmegaConf.register_resolver
    if "replace" not in inspect.signature(register).parameters:
        register = OmegaConf.register_new_resolver
    register(name, resolver, replace=True)


@functools.cache
def _resolve_refuses_a_missing_interpolation() -> bool:
    """Whether this OmegaConf's ``OmegaConf.resolve`` raises for a value
    that interpolates to a missing one (``b: ${a}`` where ``a: ???``), as
    2.4.1 does, where 2.2 and 2.3 leave the value missing. Asked of
    OmegaConf itself, not of its version: `resolve_in_place` does what the
    installed ``resolve`` does, which hydra-zen's ``zen`` calls."""
    from omegaconf import OmegaConf
    from omegaconf.errors import InterpolationToMissingValueError

    try:
        OmegaConf.resolve(OmegaConf.create({"a": "???", "b": "${a}"}))
    except InterpolationToMissingValueError:
        return True
    return False


def _set_resolved(node: Any, key: Any, value: Any) -> None:
    """``node[key] = value``; on OmegaConf 2.4's TupleConfig, which refuses
    item assignment, the method its own ``OmegaConf.resolve`` calls."""
    setter = getattr(node, "_set_item_for_resolution", None)
    if setter is not None:
        setter(key, value)
    else:
        node[key] = value


def as_config_text(value: Any) -> Any:
    """``value``, but a string holding ``${`` escaped so that OmegaConf
    reads it back as this text, not as an interpolation: each ``${`` gets a
    backslash, and the backslashes before it are doubled, as OmegaConf's
    grammar reads them (``\\${`` is a literal ``${``, ``\\\\${x}`` a
    backslash and an interpolation). The string ``'???'``, which OmegaConf
    reads as its marker of a missing value, as text this OmegaConf reads
    back as it (`_missing_as_text`), where there is one. Any other value as
    it is."""
    import re

    if isinstance(value, str) and value == "???":
        text = _missing_as_text()
        return value if text is None else text
    if not isinstance(value, str) or "${" not in value:
        return value
    return re.sub(
        r"(\\*)\$\{", lambda m: "\\" * (2 * len(m.group(1)) + 1) + "${", value
    )


@functools.cache
def _missing_as_text() -> str | None:
    """Text the installed OmegaConf reads back as the string ``'???'``, not
    as its marker of a missing value, or None where none does. Asked of
    OmegaConf, not of its version: 2.4.1 reads its own escape, ``\\???``,
    so; before it, no value is read as that string, but what a resolver
    gives is (an ``${oc.env:...}`` that gives ``'???'``, as a plain Hydra
    task reads it), so a call of OmegaConf's own ``oc.decode`` that gives it
    is. 2.4.1 reads that one as a missing value, as it does whatever a
    resolver gives that is ``'???'``."""
    from omegaconf import OmegaConf
    from omegaconf.errors import OmegaConfBaseException

    for text in ("\\???", "${oc.decode:'???'}"):
        try:
            node = OmegaConf.create({"v": text})
            if not OmegaConf.is_missing(node, "v") and node.v == "???":
                return text
        except OmegaConfBaseException:
            continue
    return None


def _execution_whitelist_active() -> bool:
    """Whether a ``hydra.utils.execution_whitelist`` context is active here
    (Hydra 1.4). Hydra has no public way to ask; its own multirun reads the
    private ``_get_active_execution_whitelist``, as hydra-zen does. Where
    that cannot be read, a whitelist counts as active: Hydra then applies
    its own default, which may warn, rather than mushin turning off checks
    a caller may have set."""
    try:
        from hydra._internal import execution_policy

        return execution_policy._get_active_execution_whitelist() is not None
    except (ImportError, AttributeError):
        return True


#: The YAML tag prefix of a ``pathlib`` path in a config OmegaConf wrote on
#: Python 3.13, where ``pathlib.Path`` and its subclasses live in
#: ``pathlib._local`` (3.14 moved them back to ``pathlib``).
_PATHLIB_LOCAL_TAG = "tag:yaml.org,2002:python/object/apply:pathlib._local."


@functools.cache
def patch_yaml_loader_for_paths() -> None:
    """Teach OmegaConf's YAML loader to read back a ``pathlib`` path written
    on Python 3.13, where it lacks that. OmegaConf writes a Path in a config
    with its class's module in the tag
    (``!!python/object/apply:pathlib._local.PosixPath`` on 3.13), and
    OmegaConf before 2.4, which hydra-core 1.3 requires, has no constructor
    for that tag: a sweep whose config holds a Path ran on 3.13 and then
    failed to read its own multirun.yaml back, and its files cannot be read
    on another Python either. OmegaConf 2.4 reads them itself. Gated on the
    loader alone, then, not on the Python, as hydra-zen gates it.

    mushin had this through its import of hydra-zen, which applies it when
    imported. Now mushin applies it where it reads such YAML: `load_yaml`,
    the loader the fast hydra.yaml read models
    (`omegaconf_yaml_loader_factory`), and the HydraDDP child
    (`mushin.lightning._pl_main`), whose ``hydra.main`` reads the job's
    config.yaml. Once applied, it holds for the process, as hydra-zen's
    did. Adapted from hydra-zen 0.17.2
    (``hydra_zen/structured_configs/_implementations.py``), Copyright (c)
    2026 Massachusetts Institute of Technology, under the MIT License, as
    mushin is."""
    try:
        from omegaconf import _utils

        original = _utils.get_yaml_loader
    except (ImportError, AttributeError):
        return  # OmegaConf 2.4.1 moved its loader, which reads the tags
    if f"{_PATHLIB_LOCAL_TAG}PosixPath" in original().yaml_constructors:
        return  # OmegaConf 2.4.0, or hydra-zen's patch, already reads them
    import pathlib

    def construct(cls):
        return lambda loader, node: cls(*loader.construct_sequence(node))

    @functools.wraps(original)
    def get_yaml_loader(*args: Any, **kwargs: Any) -> Any:
        loader = original(*args, **kwargs)
        for name in ("Path", "PosixPath", "WindowsPath"):
            loader.add_constructor(
                f"{_PATHLIB_LOCAL_TAG}{name}", construct(getattr(pathlib, name))
            )
        return loader

    _utils.get_yaml_loader = get_yaml_loader


@functools.cache
def patch_hydra_main_parser() -> None:
    """Let a ``hydra.main`` app build its argument parser on Python 3.14 and
    later with hydra-core before 1.4. argparse 3.14 checks each argument's
    help string as it is added (``'%' in help``), which Hydra 1.3's lazy
    completion help cannot answer, so the app fails (``ValueError: badly
    formed help string``) before it runs; hydra-core 1.4 fixed it. The check
    is off while Hydra builds its parser, and only then.

    mushin's one ``hydra.main`` app is the HydraDDP child
    (`mushin.lightning._pl_main`), which had this through its import of
    hydra-zen, which applies it when imported; it applies it now. mushin's
    sweeps build no parser. Adapted from hydra-zen 0.17.2
    (``hydra_zen/_py314_compat.py``), Copyright (c) 2026 Massachusetts
    Institute of Technology, under the MIT License, as mushin is."""
    import sys

    if sys.version_info < (3, 14) or hydra_at_least_14():
        return
    import argparse

    from hydra._internal import utils as hydra_utils

    original = hydra_utils.get_args_parser
    check_help = getattr(argparse.ArgumentParser, "_check_help", None)
    if check_help is None:
        return  # an argparse without the check

    @functools.wraps(original)
    def get_args_parser() -> Any:
        argparse.ArgumentParser._check_help = lambda self, action: None
        try:
            return original()
        finally:
            argparse.ArgumentParser._check_help = check_help

    hydra_utils.get_args_parser = get_args_parser
    # `hydra.main` imports it by name; the module, not the decorator that
    # `hydra.main` names on the package.
    main_module = sys.modules.get("hydra.main")
    if main_module is not None:
        main_module.get_args_parser = get_args_parser


class NotSet:
    """The ``version_base`` that means "leave it out": Hydra is then called
    without one, and picks its own default (Hydra 1.3 warns, and picks
    1.1's). Like hydra-zen's ``_NotSet``, which it stands in for now that
    mushin launches on its own (`launch`), the class itself is the marker; a
    caller who still passes hydra-zen's gets the same
    (`resolve_version_base`), and ``run()``'s annotation (``type[Any]``)
    takes either."""


def _is_hydra_zens_not_set(value: Any) -> bool:
    """Whether ``value`` is hydra-zen's private ``_NotSet``, which ``run()``
    handed on to hydra-zen's ``launch`` before mushin launched on its own.
    Looked up rather than imported: a caller who holds it has imported it,
    and this way the check does not import hydra-zen."""
    import sys

    module = sys.modules.get("hydra_zen._launch")
    # Not `value is getattr(...)` alone: a hydra-zen without the name would
    # make a caller's None its marker.
    marker = getattr(module, "_NotSet", None)
    return marker is not None and value is marker


class _VersionBaseDefault(str):
    """``run()``'s default ``version_base``: ``"1.3"`` as a string, so
    ``help()`` and any comparison see what it means on Hydra 1.3, but told
    apart from a ``"1.3"`` a caller passes. On Hydra 1.4, which deprecates the
    parameter and warns whenever it is given, the default is not passed at all
    (`resolve_version_base`)."""

    __slots__ = ()


#: ``run()``'s default ``version_base``. Hydra 1.3 needs it: without one it
#: warns and falls back to 1.1's defaults (`hydra.job.chdir` among them).
VERSION_BASE_DEFAULT = _VersionBaseDefault("1.3")


def resolve_version_base(version_base: Any) -> Any:
    """The ``version_base`` to give Hydra for what a caller passed to
    ``run()``: as given on Hydra 1.3 (the default being "1.3"); on Hydra 1.4,
    `NotSet` for the default and for None, which there means the same as
    omitting it and warns as any value does. An explicit version is passed
    on: Hydra 1.4 warns that the parameter is deprecated, and raises for one
    it no longer supports (such as "1.1"), which is the caller's to see. On
    1.4, leaving it out changes only ``hydra.runtime.version_base`` in each
    job's hydra.yaml ('1.4' for '1.3'): 1.4 has no older defaults left to
    choose. hydra-zen's ``_NotSet`` is `NotSet`, on every version."""
    if version_base is NotSet or _is_hydra_zens_not_set(version_base):
        return NotSet
    # By type, not identity: a copy or an unpickled default is still one.
    default = isinstance(version_base, _VersionBaseDefault)
    if not hydra_at_least_14():
        return str(version_base) if default else version_base
    if default or version_base is None:
        return NotSet
    return version_base


def version_base_kwargs(version_base: Any) -> dict[str, Any]:
    """Keyword arguments for anything that reads a missing ``version_base`` as
    "Hydra's own default" (Hydra's ``initialize`` and ``hydra.main``, and
    hydra-zen's ``launch``, which tests call): ``version_base`` as
    `resolve_version_base` gives it, or nothing when that is `NotSet`."""
    resolved = resolve_version_base(version_base)
    return {} if resolved is NotSet else {"version_base": resolved}


@functools.cache
def _store_takes_replace() -> bool:
    import inspect

    from hydra.core.config_store import ConfigStore

    try:
        return "replace" in inspect.signature(ConfigStore.store).parameters
    except (TypeError, ValueError):
        return False


def execution_whitelist(targets: Any) -> Any:
    """A context in which Hydra may instantiate the config targets named in
    ``targets`` (a target, a list of them, ``"pkg.*"`` for a package):
    Hydra 1.4's ``hydra.utils.execution_whitelist``, which warns of a target
    instantiated outside one (Hydra 1.5 refuses it), and does so for
    ``hydra.callbacks``; nothing on Hydra 1.3, which has no such check. The
    launch carries the whitelist into each job."""
    import contextlib

    import hydra.utils

    allow = getattr(hydra.utils, "execution_whitelist", None)
    return contextlib.nullcontext() if allow is None else allow(targets)


def store_config(name: str, node: Any) -> None:
    """Store ``node`` in Hydra's ConfigStore under ``name``, replacing what is
    there. Hydra 1.4 warns (Hydra15MigrationWarning, a UserWarning shown by
    default) when a name is stored twice without ``replace=`` and says 1.5
    will raise, so it is told to replace. Hydra 1.3 has no ``replace=``, and
    replaced silently; there the entry is dropped first, which gives the same
    end state."""
    from hydra.core.config_store import ConfigStore

    # By the parameter, not the version: what matters is whether this store
    # takes `replace=`, which Hydra 1.5 needs on a collision.
    if _store_takes_replace():
        ConfigStore.instance().store(name=name, node=node, replace=True)
    else:
        forget_config(name)
        ConfigStore.instance().store(name=name, node=node)


def forget_config(name: str) -> None:
    """Drop ``name`` from Hydra's ConfigStore, if it is there: what
    `store_config` does on a Hydra without ``replace=``, and what tests do
    after hydra-zen's ``launch``, which stores without ``replace=`` (so its
    next store under that name would warn on Hydra 1.4, and raise on 1.5).
    The store keys a top-level config as ``<name>.yaml``, as
    ``ConfigStore.store`` does; ``repo`` is its table in every Hydra mushin
    supports."""
    from hydra.core.config_store import ConfigStore

    key = name if name.endswith(".yaml") else f"{name}.yaml"
    ConfigStore.instance().repo.pop(key, None)


def _task_config(config: Any, to_dictconfig: bool) -> Any:
    """``config`` as `launch` stores it. With ``to_dictconfig``, a dataclass
    (type or instance) becomes a plain ``DictConfig`` of its values, without
    the types a structured config checks overrides against; anything else is
    stored as given, as hydra-zen's ``launch`` did."""
    import dataclasses

    if to_dictconfig and dataclasses.is_dataclass(config):
        from omegaconf import OmegaConf

        return OmegaConf.create(OmegaConf.to_container(OmegaConf.structured(config)))
    return config


@contextlib.contextmanager
def initialized(
    config: Any,
    *,
    to_dictconfig: bool,
    config_name: str,
    job_name: str,
    version_base: Any,
    launch_logging: LaunchLogging | None = None,
) -> Iterator[Any]:
    """Hydra set up to compose ``config`` as `launch` composes it: stored
    (`_task_config`, `store_config`) under ``config_name``, and Hydra
    initialized with no config dir, ``job_name`` and ``version_base`` (what a
    caller passed to ``run()``; `version_base_kwargs`). Yields
    ``GlobalHydra.instance()``. The caller's Hydra state is left as it was
    found, on an error too (`callers_hydra_state`, which takes
    ``launch_logging``), so this runs inside a ``@hydra.main`` app as well;
    that includes the ConfigStore's entry under ``config_name``, which holds
    the caller's own config again, or nothing (`_stored`)."""
    from hydra import initialize
    from hydra.core.global_hydra import GlobalHydra

    with (
        callers_hydra_state(launch_logging),
        _stored(config_name, _task_config(config, to_dictconfig)),
        initialize(
            config_path=None, job_name=job_name, **version_base_kwargs(version_base)
        ),
    ):
        yield GlobalHydra.instance()


@contextlib.contextmanager
def _stored(name: str, node: Any) -> Iterator[None]:
    """``node`` stored in Hydra's ConfigStore under ``name`` (`store_config`)
    while this lasts; then the store holds under ``name`` what it held
    before, on an error too: a config the caller stored there itself (a
    ``@hydra.main`` app's own, say, which its later ``compose`` reads), or
    nothing. Nothing reads the entry once the launch has returned: a job
    that runs elsewhere took Hydra's state, the ConfigStore included, with
    it. Put back on the store this found: a job run in this process may have
    installed a copy of it (`callers_hydra_state`)."""
    from hydra.core.config_store import ConfigStore

    store = ConfigStore.instance()
    key = name if name.endswith(".yaml") else f"{name}.yaml"
    callers = store.repo.get(key)
    store_config(name, node)
    try:
        yield
    finally:
        if callers is None:
            store.repo.pop(key, None)
        else:
            store.repo[key] = callers


@contextlib.contextmanager
def callers_hydra_state(
    launch_logging: LaunchLogging | None = None,
) -> Iterator[None]:
    """Hydra's process-wide state as the caller had it, put back on the way
    out, whatever happened inside. ``launch_logging``, which the launch
    fills while it runs, says what its logging configs configure
    (`_callers_logging`).

    Inside a ``@hydra.main`` app, Hydra is initialized (GlobalHydra holds the
    app's Hydra, and its config search path) and its HydraConfig holds the
    app's config, while the body runs. Hydra's ``initialize``, which
    `initialized` needs, refuses an initialized GlobalHydra ("GlobalHydra is
    already initialized"), so a run() in an app failed; mushin has launched
    through it since before it had a launch of its own (hydra-zen's launch
    did the same). Here the caller's GlobalHydra is cleared for the launch,
    and given its Hydra back after.

    What is put back, all of it on every Hydra mushin supports:

    - Hydra's singletons (``Singleton._instances``), the objects themselves,
      so a reference the caller holds stays live. A launcher whose jobs run
      in this process (joblib with ``n_jobs=1``) installs the driver's
      Singleton state in each job (``Singleton.set_state``): a deep copy, so
      the HydraConfig, the ConfigStore and the rest were new objects once
      the launch returned. One the launch created is kept: Plugins and
      SourcesRegistry, on a process's first launch, hold what Hydra
      registers once, when it first scans for plugins (``set_state``
      rescans, and on Hydra 1.4 the plugins registered twice warn).
    - What the launch sets in them: GlobalHydra's Hydra (the caller's, or
      none), the HydraConfig's config (Hydra's own jobs restore it only on
      the object current at their end), VersionBase's ``version_base`` (set
      by ``initialize`` from run()'s ``version_base``) and JobRuntime's job
      name (``initialize``'s ``job_name``). Inside an app the last two are
      the app's own: a later ``compose`` reads them
      (``hydra.runtime.version_base``, ``hydra.job.name``), and so does the
      next job of the app's own multirun when its launcher runs it in this
      process, for its job name, its log file and, through the version base,
      whether Hydra changes into its directory.
    - OmegaConf's resolver table, which ``Singleton.set_state`` replaces
      with a copy too (a resolver registered in place, as Hydra registers
      its own, stays).
    - The caller's logging (`_callers_logging`), inside an app or not: a
      script's ``logging.basicConfig(filename=..., filemode="w")`` keeps
      getting its lines after run(), and the launch leaves no handler of
      its own (Hydra's console one, a job's log file) on any logger, nor a
      level on a logger its configs name that the caller had not made.

    The ConfigStore is the caller's, and keeps what the launch adds to it
    but one entry: what `initialized` stores under the task's config name
    is taken out again (`_stored`). The configs a plugin's module stores
    when Hydra first imports it stay, as they must: Python imports a module
    once, so they would not be stored again."""
    import copy

    from hydra.core.global_hydra import GlobalHydra
    from hydra.core.hydra_config import HydraConfig
    from hydra.core.singleton import Singleton
    from hydra.core.utils import JobRuntime
    from hydra.version import VersionBase
    from omegaconf.basecontainer import BaseContainer

    hydra_config = HydraConfig.instance()
    callers_cfg = hydra_config.cfg
    # Made now if the caller has none yet, so what is put back is the
    # default a later read would have made.
    version_base = VersionBase.instance()
    callers_version_base = version_base.version_base
    job_runtime = JobRuntime.instance()
    # `JobRuntime.set` writes into this config in place.
    callers_job_runtime = copy.deepcopy(job_runtime.conf)
    resolvers = BaseContainer._resolvers
    instances = dict(Singleton._instances)
    global_hydra = instances.get(GlobalHydra)
    callers_hydra = None if global_hydra is None else global_hydra.hydra
    if global_hydra is not None:
        global_hydra.clear()
    try:
        with _callers_logging(launch_logging or LaunchLogging()):
            yield
    finally:
        Singleton._instances = {**Singleton._instances, **instances}
        if global_hydra is None:
            # As Hydra's `initialize` leaves it: no GlobalHydra.
            Singleton._instances.pop(GlobalHydra, None)
        else:
            global_hydra.hydra = callers_hydra
        hydra_config.cfg = callers_cfg
        # Assigned, not `setbase`: Hydra 1.3's asserts a `Version`, and the
        # caller's may be Hydra's "unspecified" marker.
        version_base.version_base = callers_version_base
        job_runtime.conf = callers_job_runtime
        BaseContainer._resolvers = resolvers


@contextlib.contextmanager
def _callers_logging(launch_logging: LaunchLogging) -> Iterator[None]:
    """The caller's logging (a script's, a ``@hydra.main`` app's, a test
    runner's), kept working through a launch and put back after it.

    The launch configures logging Hydra's way for itself and each job
    (``with_log_configuration``, run()'s default) with
    ``logging.config.dictConfig``, which closes every handler in the
    process: each one in ``logging._handlerList``, where a handler lists
    itself when made. A closed handler does not always work again. A
    ``FileHandler`` opened with mode ``'w'`` never reopens (CPython's
    guard, bpo-42378: reopening would truncate its file), so the caller's
    log (a file ``logging.basicConfig`` opened with ``filemode="w"``)
    stopped getting its lines with no error; a ``MemoryHandler`` drops its
    target, and a handler of the caller's own may not reopen at all. So for
    the launch the handlers the process has are taken out of that list,
    which hides them from ``dictConfig`` and changes nothing else about
    them (``dictConfig`` still clears ``logging._handlers``, the handlers by
    name, which is filled again after).

    Afterwards, what the launch's logging configuration did is undone, and
    nothing else: the launch is known by the loggers it configures, not by
    its handlers. A ``dictConfig`` configures the root logger and the keys
    of its ``loggers:`` (``hydra.hydra_logging.loggers``,
    ``hydra.job_logging.loggers``), resets each existing child of those
    keys (level NOTSET, no handlers, ``propagate`` on), and sets
    ``disabled`` on every other existing logger (to its
    ``disable_existing_loggers``); ``hydra.verbose`` sets its names to
    DEBUG (``launch_logging`` notes them, and whether a ``dictConfig``
    disables the existing loggers). So:

    - The root logger, and each logger ``launch_logging`` names that the
      caller had, get back their handlers, filters, level, ``propagate``
      and ``disabled``; one the caller had not made, or had only as a placeholder (``my_project``
      while it logs through ``my_project.sub``), is left as a new logger
      is: no handlers, level NOTSET, no filters, ``propagate`` on, enabled.
      Left as the launch set it, a DEBUG level on ``my_project`` let a
      script's ``my_project.sub`` log DEBUG lines after run(), its
      ``propagate=false`` kept them from the script's own handlers, and
      its handler sent them to the last job's log.
    - Each child of a configured key that the caller had gets back the same.
    - Every other logger the caller had gets back ``disabled`` only: a
      ``hydra/job_logging=disabled`` disabled each of them for good. Where
      a ``dictConfig`` disables the existing loggers, so does one the
      caller had not made that is disabled now: a logger a library the
      task imports made in one job (``transformers``' own) was disabled by
      the next job's ``dictConfig``, and stayed so for the process.
    - The handlers this takes off those loggers (the launch's, and
      whatever other code put there while it ran) are closed where no
      logger holds them any more, as the next ``dictConfig`` would close
      them; a handler the caller had is never closed.
    - Any other logger is left alone: a handler the caller put on its own
      logger stays on it, though an earlier ``dictConfig`` (a library's
      own, at import) took it out of ``logging._handlers``, and so does one
      a library or the task gives its own logger while the sweep runs
      (``dictConfig`` of its logger alone, an import-time
      ``addHandler(logging.NullHandler())``). Known by its name, as
      ``dictConfig`` names its handlers, such a handler was taken for the
      launch's and closed.
    - The caller's handlers are listed again, so that ``logging.shutdown``
      flushes and closes them when the process exits.

    This reaches into the stdlib's private ``logging._handlerList`` and
    ``logging._handlers`` (under ``logging._lock``, which ``logging`` holds
    to change them) because nothing public can: ``dictConfig`` closes
    whatever that list holds (``logging.config._clearExistingHandlers``),
    and ``logging.shutdown`` flushes at exit only what it holds, so a
    handler left out of it for good would lose what it buffers. The use
    stays here, beside Hydra's internals: the scan in
    tests/test_upstream_internals.py fails on a ``logging._x`` anywhere else
    in mushin, and that file's contract test pins what this relies on, on
    every Python CI runs."""
    import logging

    manager = logging.Logger.manager
    root = logging.getLogger()
    had = {
        name: logger
        for name, logger in list(manager.loggerDict.items())
        if isinstance(logger, logging.Logger)
    }
    state = {
        id(logger): (
            list(logger.handlers),
            list(logger.filters),
            logger.level,
            logger.propagate,
            logger.disabled,
        )
        for logger in (root, *had.values())
    }
    # Under the lock `logging` takes to change these.
    with logging._lock:
        listed = logging._handlerList[:]
        named = dict(logging._handlers)
        del logging._handlerList[:]
    try:
        yield
    finally:
        callers = {id(handler) for wr in listed if (handler := wr()) is not None}
        callers.update(id(handler) for handler in named.values())
        # The loggers the launch's logging configures: the root logger,
        # those its configs name (made by it, or the caller's), and the
        # caller's children of a `dictConfig`'s keys, which it resets.
        configured = {id(root): root}
        loggers = launch_logging.loggers
        for name in loggers:
            logger = root if name == "root" else manager.loggerDict.get(name)
            if isinstance(logger, logging.Logger):
                configured[id(logger)] = logger
        prefixes = tuple(f"{name}." for name, by_config in loggers.items() if by_config)
        if prefixes:
            for name, logger in had.items():
                if name.startswith(prefixes):
                    configured[id(logger)] = logger
        dropped = {}
        for key, logger in configured.items():
            handlers, filters, level, propagate, disabled = state.get(
                key, ([], [], logging.NOTSET, True, False)
            )
            kept = {id(handler) for handler in handlers}
            dropped.update(
                (id(handler), handler)
                for handler in logger.handlers
                if id(handler) not in kept
            )
            logger.handlers = handlers
            logger.filters = filters
            logger.setLevel(level)
            logger.propagate = propagate
            logger.disabled = disabled
        for logger in had.values():
            if id(logger) not in configured:
                logger.disabled = state[id(logger)][4]
        if launch_logging.disables_existing:
            for name, logger in list(manager.loggerDict.items()):
                if (
                    name not in had
                    and isinstance(logger, logging.Logger)
                    and id(logger) not in configured
                ):
                    logger.disabled = False
        attached = {
            id(handler)
            for logger in [root, *manager.loggerDict.values()]
            for handler in getattr(logger, "handlers", ())
        }
        try:
            for key, handler in dropped.items():
                if key not in attached and key not in callers:
                    handler.close()
        finally:
            # After the closes: a handler's `close` drops its name from
            # `logging._handlers`, and a launch's handler may share a name
            # with one of the app's.
            with logging._lock:
                logging._handlerList[:0] = listed
                logging._handlers.update(named)


def launch(
    config: Any,
    task_function: Callable[[Any], Any],
    *,
    overrides: Sequence[str],
    version_base: Any,
    to_dictconfig: bool,
    config_name: str,
    job_name: str,
    with_log_configuration: bool,
    check_dirs: Callable[[JobDirs], None] | None = None,
) -> Any:
    """Run ``task_function`` over the sweep ``overrides`` describe, on
    ``config``, as ``python app.py --multirun <overrides>`` would: Hydra's own
    multirun (``Hydra.multirun``) composes the config (`initialized`), runs
    the callbacks, and builds the sweeper through its plugin registry.
    Returns what the sweeper returns: for Hydra's basic sweeper, a list of
    batches, each a list of ``JobReturn``.

    In place of hydra-zen's ``launch``, which repeats those steps itself,
    through Hydra internals of its own, and so lacks what Hydra has added to
    them since. On Hydra 1.4, ``Hydra.multirun`` installs the sweep's own
    config while the sweeper and launcher run, so a ``${hydra:...}`` in a
    raw ``hydra.sweep.dir`` override resolves (``run()`` resolves its
    ``working_dir`` before the launch, as `sweep_dir`, and launches with
    what it gives), and it calls the
    callbacks' ``on_multirun_end`` even when a job raises. ``Hydra.multirun``
    is internal, but takes the same arguments in every Hydra mushin supports
    (1.3.7 to 1.4).

    ``check_dirs``, given, is handed where the jobs will run (`job_dirs`)
    once the sweep's config is composed, before any job runs, and may
    raise to refuse the launch (`_reading_the_sweep_config`)."""
    import dataclasses

    # A dataclass config can come back from a sweep emptied: cloudpickle
    # before 3.0 resets the fields of a class defined at run time
    # (`make_config`, `builds`) when it unpickles that class in the process
    # that defined it (cloudpipe/cloudpickle#386), as the driver does with
    # what the submitit launchers' jobs send back. Checked through
    # `submitit_local`: cloudpickle 2.2.1 empties it, 3.0.0 does not.
    # submitit accepts cloudpickle 1.2.1 and later, so a user can still have
    # it, and the next run() of that config then fails on parameters it says
    # no config provides, far from the cause. hydra-zen's `launch` warned of
    # it, and so does this: two counts of a dataclass's fields.
    fields_before = (
        len(dataclasses.fields(config)) if dataclasses.is_dataclass(config) else 0
    )
    # `initialized` leaves the caller's Hydra state as it found it, the
    # jobs' replacement of it included (`callers_hydra_state`), and the
    # loggers the sweep's config configures as new ones (`launch_logging`).
    launch_logging = LaunchLogging()
    with initialized(
        config,
        to_dictconfig=to_dictconfig,
        config_name=config_name,
        job_name=job_name,
        version_base=version_base,
        launch_logging=launch_logging,
    ) as global_hydra:
        hydra = global_hydra.hydra
        assert hydra is not None  # set by `initialize`
        with _reading_the_sweep_config(hydra, launch_logging, check_dirs):
            jobs = hydra.multirun(
                config_name=config_name,
                task_function=task_function,
                overrides=list(overrides),
                with_log_configuration=with_log_configuration,
            )
    if fields_before and not dataclasses.fields(config):
        import warnings

        warnings.warn(
            "The sweep emptied its dataclass config: cloudpickle older than "
            "3.0, which the submitit launchers use, clears the fields of a "
            "dataclass defined at run time (make_config's, builds') when it "
            "unpickles it in the process that defined it "
            "(https://github.com/cloudpipe/cloudpickle/issues/386). This "
            "process cannot run that config again. Upgrade cloudpickle, or "
            "pass run(to_dictconfig=True), which stores a DictConfig in its "
            "place.",
            stacklevel=2,
        )
    return jobs


class UnresolvedSweepDir(Exception):
    """A sweep's ``hydra.sweep.dir`` that its own config cannot resolve
    (`sweep_dir`). ``per_job`` names what it reads that only each job's
    config holds; otherwise it is chained from OmegaConf's error, which
    says why. ``unplaced``: what it reads takes no placeholder there
    (`_place_mark`), so it was not resolved."""

    def __init__(
        self, message: str, per_job: Sequence[str] = (), *, unplaced: bool = False
    ) -> None:
        super().__init__(message)
        self.per_job = list(per_job)
        self.unplaced = unplaced


def sweep_dir(
    config: Any,
    *,
    overrides: Sequence[str],
    version_base: Any,
    to_dictconfig: bool,
    config_name: str,
    job_name: str,
) -> str:
    """The sweep dir of the sweep `launch` would run from these arguments:
    its config composed as ``Hydra.multirun`` composes it (`initialized`),
    and installed as the HydraConfig while ``hydra.sweep.dir`` is resolved
    from it, as Hydra 1.4's multirun installs it for its sweeper and
    launcher, which make the dir and save ``multirun.yaml`` there. So
    ``${hydra:job.name}``, an ``${oc.select:hydra.job.name,x}`` and a
    resolver of the caller's own read the sweep's config, not whatever
    HydraConfig the process holds (a ``@hydra.main`` app's own), and the
    caller's is put back after (`callers_hydra_state`).

    ``run()`` resolves its ``working_dir`` here once, reads the dir this
    gives before the launch (to resume, to refuse a second driver) and
    launches with it as a literal ``hydra.sweep.dir``, so the dir it reads
    and the one Hydra writes are the same string: resolved twice, a
    ``${now:...}`` would differ, and Hydra 1.3, whose multirun installs no
    HydraConfig, fails a ``${hydra:...}`` in its launcher.

    What only each job's config holds cannot name the one dir every cell
    is written under. Hydra sets each job's from that job's own overrides,
    so it is read off the sweep's, as Hydra parses them
    (``hydra.overrides.task``), not listed: each swept key's whole value
    (a dict-valued parameter's, a mark in each field its default in the
    config declares: `_swept_keys`), the node a swept config group fills and
    its ``hydra.runtime.choices`` entry, the swept entries of
    ``hydra.overrides.task`` (``seed=<mark>``), and what Hydra
    leaves unset (``???``) here and sets in each job (``hydra.job.num``,
    ``hydra.runtime.output_dir``). Hydra 1.3 writes
    ``hydra.job.override_dirname`` from the overrides as it composes (1.4
    defines it by its ``hydra_override_dirname`` resolver): with
    ``hydra.job.config.override_dirname.exclude_keys`` covering every swept
    key it holds only the fixed entries, the same in every job; else it is
    marked too.

    Each is replaced, for this resolution only, by a mark: a fixed text
    named after its key, the same on every call. A dir that holds a mark
    as it is (``out/lr_${lr}``, ``${hydra:overrides.task}``, Hydra 1.4's
    ``${hydra_override_dirname:}`` keeping a swept key), or whose
    resolution fails on one (a typed field cannot hold the text: its
    error names it), reads what only each job holds, and is refused. Left
    as Hydra has them, Hydra's ``hydra`` resolver selects an unset value as
    None (``${hydra:runtime.output_dir}/s`` resolved to ``None/s``), and a
    swept group's default named the dir every cell ran under.

    A dir that writes a mark out changed (hashed, cut short, re-cased by a
    resolver of the caller's own), or leaves it out (a resolver keeping
    the overrides but the swept ones, as Hydra's ``exclude_keys`` does),
    names one dir for the whole sweep, the same on every call, as Hydra
    names ``hydra.sweep.dir`` for a sweep from its own config: run()
    launches there, and a resume finds it again. The dir is resolved once:
    a clock, or a resolver that makes the dir it names, is read once.
    Naming each cell after its own values is ``hydra.sweep.subdir``'s.

    Raises `UnresolvedSweepDir` where the sweep's config cannot resolve it,
    naming what it read that only each job's holds (what OmegaConf's error
    names, else what the dir's paths read: `_keys_read`); a compose that
    fails raises as `launch` would."""
    import re

    from hydra.core.hydra_config import HydraConfig
    from hydra.types import RunMode
    from omegaconf import OmegaConf, read_write

    with initialized(
        config,
        to_dictconfig=to_dictconfig,
        config_name=config_name,
        job_name=job_name,
        version_base=version_base,
    ) as global_hydra:
        hydra = global_hydra.hydra
        assert hydra is not None  # set by `initialize`
        cfg = hydra.compose_config(
            config_name=config_name,
            overrides=list(overrides),
            run_mode=RunMode.MULTIRUN,
            with_log_configuration=False,
        )
        if hydra_at_least_14() and cfg.hydra.mode is None:
            cfg.hydra.mode = RunMode.MULTIRUN  # as 1.4's multirun sets it
        from hydra.core.override_parser.overrides_parser import OverridesParser

        task = OmegaConf.to_container(cfg.hydra.overrides.task, resolve=False)
        swept = [
            (i, override)
            for i, override in enumerate(OverridesParser.create().parse_overrides(task))
            if override.is_sweep_override()
        ]
        # Each per-job value's key, and the shape its mark takes (None for
        # one text).
        per_job: list[tuple[str, Any]] = [
            *(
                (key, None)
                for key in _unset_keys(
                    OmegaConf.to_container(cfg.hydra, resolve=False), "hydra"
                )
            ),
            *_swept_keys(
                cfg,
                [override for _, override in swept],
                functools.partial(
                    names_group,
                    global_hydra.config_loader(),
                    config_name=config_name,
                    overrides=overrides,
                ),
            ),
        ]
        try:
            excluded = OmegaConf.select(
                cfg, "hydra.job.config.override_dirname.exclude_keys"
            )
        except Exception:  # noqa: BLE001 - excludes nothing it can read
            excluded = None
        if not {override.key_or_group for _, override in swept} <= set(excluded or ()):
            per_job.append(("hydra.job.override_dirname", None))
        marks: dict[str, str] = {_OVERRIDES_MARK: "hydra.overrides.task"}

        def mark_for(key: str) -> str:
            """The mark of ``key``: a text no value holds, the same each
            time, ending where no other's would go on (``seed`` and
            ``seed_x``), and no other key's (``a.b`` and ``a_b``): each
            character a mark cannot hold, and ``_``, is written as its
            code point between two ``_``, so no key's is `_OVERRIDES_MARK`
            either."""
            escaped = re.sub(r"\W|_", lambda c: f"_{ord(c[0]):x}_", key)
            mark = "mushin-per-job-" + escaped + "-end"
            marks.setdefault(mark, key)
            return mark

        with read_write(cfg), read_write(cfg.hydra):
            for i, _ in swept:
                # As text: a resolver iterating the list then reads each
                # entry (Hydra's own, or the caller's leaving the swept
                # ones out) without resolving it.
                prefix = task[i].partition("=")[0]
                cfg.hydra.overrides.task[i] = f"{prefix}={_OVERRIDES_MARK}"
            unplaced = [
                key
                for key, shape in per_job
                if _place_mark(cfg, key, shape, mark_for(key))
            ]
        # A dict or list that takes no mark in its fields (`_place_mark`) has
        # one in none, or in some: a read of it, however it reaches it (a
        # key holding a read, a relative path, a resolver taking `_root_`),
        # may take a fallback or the default, or fail on Hydra 1.4 only. So
        # while one is swept, a dir that reads the config at all is refused
        # unresolved, the same on either.
        if unplaced and _reads_config(
            OmegaConf.to_container(cfg.hydra.sweep, resolve=False)["dir"]
        ):
            raise UnresolvedSweepDir("it takes no placeholder", unplaced, unplaced=True)
        HydraConfig.instance().set_config(cfg)
        try:
            pinned = str(cfg.hydra.sweep.dir)
        except Exception as e:  # OmegaConf's error says why
            # It names the mark, or the key that holds one where it was read
            # as a container (a swept group's node a `+group=` sweep adds,
            # which the sweep's config does not compose). Where it names
            # neither (a resolver of the caller's own that takes a dict and
            # was given a mark's text), the keys the dir's paths read are
            # named.
            read = list(
                dict.fromkeys(
                    k for m, k in marks.items() if m in str(e) or f"`{k}`" in str(e)
                )
            ) or _keys_read(
                OmegaConf.to_container(cfg.hydra.sweep, resolve=False)["dir"],
                dict.fromkeys(marks.values()),
            )
            raise UnresolvedSweepDir(str(e), read) from e
        read = list(dict.fromkeys(k for m, k in marks.items() if m in pinned))
        if read:
            raise UnresolvedSweepDir(f"it reads {', '.join(read)}", read)
        return pinned


#: What `sweep_dir` writes in place of each swept entry's values in
#: ``hydra.overrides.task``. A dir that hashes the overrides
#: (``${hydra:overrides.task}``) resolves, and is named by, the entries with
#: this text in them: it is fixed, so such a dir stays where it was from one
#: release to the next, and a resume finds its cells.
_OVERRIDES_MARK = "mushin-per-job-hydra_overrides_task-end"


def _grammar_nodes(text: str) -> list[Any] | None:
    """Every node of OmegaConf's parse tree of ``text``, as OmegaConf
    parses a value; None where it cannot (no interpolation OmegaConf
    resolves)."""
    from omegaconf import grammar_parser

    try:
        stack = [grammar_parser.parse(text)]
    except Exception:  # noqa: BLE001 - not a value OmegaConf parses
        return None
    nodes = []
    while stack:
        node = stack.pop()
        nodes.append(node)
        stack.extend(getattr(node, "children", None) or [])
    return nodes


def interpolation_error(text: str) -> str | None:
    """Why OmegaConf's grammar cannot read ``text`` as a config value (an
    unclosed ``${``, an interpolation of no key such as ``${}``), else None.
    Hydra keeps each job's override text in the job's config, which reads
    a ``${`` in it so; one it cannot read failed the whole sweep, before
    any cell ran (`run()` asks this first)."""
    from omegaconf import grammar_parser

    try:
        grammar_parser.parse(text)
    except Exception as error:  # noqa: BLE001 - OmegaConf's grammar errors
        return (str(error).splitlines() or [""])[0] or type(error).__name__
    return None


#: Resolvers whose arguments are no config path: an environment variable's
#: name, text to decode or to build a config from, a time format.
_NO_PATH_RESOLVERS = frozenset({"oc.env", "oc.decode", "oc.create", "now"})


def _keys_read(text: str, keys: Iterable[str]) -> list[str]:
    """Those of ``keys`` ``text`` reads by a path: an interpolation's
    (``${opt}``, ``${opt.lr}``, given to a resolver as ``${h:${opt}}``), or
    a resolver's argument, written as one, which ``oc.select`` and a
    resolver of the caller's own taking ``_root_`` read
    (``${oc.select:opt.lr,0}``): the key at that path, one under it, or
    one holding it. Hydra's ``hydra`` resolver reads its argument under
    ``hydra`` (``${hydra:runtime.choices.model}``). Asked of OmegaConf's own
    grammar; a relative path, one an interpolation names, and an argument of
    a resolver that reads none (``oc.env``'s) read none of them here."""
    import re

    def parts(key: str) -> tuple[str, ...]:
        return tuple(re.findall(r"[^.\[\]]+", key))

    paths = []
    for node in _grammar_nodes(text) or ():
        kind = type(node).__name__
        if kind == "InterpolationNodeContext":
            written = [node.getText()[2:-1]]
        elif kind == "InterpolationResolverContext":
            resolver = node.resolverName().getText()
            if resolver in _NO_PATH_RESOLVERS:
                continue
            arguments = node.sequence()
            written = [
                element.getText().strip().strip("'\"")
                for element in (arguments.element() if arguments else ())
            ]
            if resolver == "hydra":
                # Hydra's own resolver reads its path under `hydra`
                # (`${hydra:runtime.choices.model}`), not from the root:
                # `${hydra:job.name}` reads no swept `job`.
                written = [f"hydra.{path}" for path in written]
        else:
            continue
        paths.extend(
            parts(path)
            for path in written
            if re.fullmatch(r"[^\s'\"${}:,.][^\s'\"${}:,]*", path)
        )
    return [
        key
        for key, at in ((key, parts(key)) for key in keys)
        if any(path[: len(at)] == at or at[: len(path)] == path for path in paths)
    ]


#: Resolvers that read none of the config they are resolved in: an
#: environment variable, the clock, and Hydra's own node, which `sweep_dir`
#: marks where each job sets it.
_READ_NO_CONFIG = frozenset({"oc.env", "now", "hydra"})


def _reads_config(text: str) -> bool:
    """Whether ``text`` reads the config it is resolved in at all, as
    OmegaConf's grammar parses it: an interpolation of any key (``${out}``,
    a relative ``${..x}``), or any resolver but those of `_READ_NO_CONFIG`
    (``oc.select``'s, one taking ``_root_``), in an argument of one too
    (``${oc.env:X,${out}}``)."""
    for node in _grammar_nodes(text) or ():
        kind = type(node).__name__
        if kind == "InterpolationNodeContext" or (
            kind == "InterpolationResolverContext"
            and node.resolverName().getText() not in _READ_NO_CONFIG
        ):
            return True
    return False


def reads_config(value: Any) -> bool:
    """Whether ``value``, unresolved, reads the config it is resolved in
    (`_reads_config`): a string, or any string in a list or dict, as a
    config or an override holds it (``["${x}"]``)."""
    from collections.abc import Iterable, Mapping

    if isinstance(value, str):
        return _reads_config(value)
    if isinstance(value, Mapping):
        return any(reads_config(item) for item in value.values())
    if isinstance(value, Iterable) and not isinstance(value, bytes):
        return any(reads_config(item) for item in value)
    return False


def _reads_key(text: str, key: str) -> bool:
    """Whether ``text`` may read top-level ``key`` of the config it is
    resolved in, as OmegaConf's grammar parses it: an interpolation of the
    key or of one under it (``${x}``, ``${x.a}``, ``${x[0]}``), one whose
    key is relative or itself interpolated (``${..x}``, ``${${k}}``), which
    may name it, or a resolver that reads the config at all
    (`_reads_config`: ``${oc.select:x}``), in an argument of one too."""
    for node in _grammar_nodes(text) or ():
        kind = type(node).__name__
        if kind == "InterpolationResolverContext":
            if node.resolverName().getText() not in _READ_NO_CONFIG:
                return True
        elif kind == "InterpolationNodeContext":
            inner = node.getText()[2:-1].strip()  # within `${` and `}`
            if inner.startswith(".") or "${" in inner:
                return True
            head = inner
            for cut in (".", "["):
                head = head.split(cut, 1)[0]
            if head == key:
                return True
    return False


def reads_key(value: Any, key: str) -> bool:
    """Whether ``value``, unresolved, may read top-level ``key`` of the
    config it is resolved in (`_reads_key`): a string, or any string in a
    list or dict, as a config or an override holds it (``"${x}"``)."""
    from collections.abc import Iterable, Mapping

    if isinstance(value, str):
        return _reads_key(value, key)
    if isinstance(value, Mapping):
        return any(reads_key(item, key) for item in value.values())
    if isinstance(value, Iterable) and not isinstance(value, bytes):
        return any(reads_key(item, key) for item in value)
    return False


def _shaped(shape: Any, mark: str) -> Any:
    """``mark`` in each leaf of ``shape`` (`_shape`: a dict, or a list, of
    the keys or elements a default holds, nested), or ``mark`` itself where
    it is neither. An empty dict or list holds one, so that it is never
    without a mark: ``{mark: mark}``, ``[mark]``."""
    if isinstance(shape, dict):
        return {key: _shaped(value, mark) for key, value in shape.items()} or {
            mark: mark
        }
    if isinstance(shape, list):
        return [_shaped(value, mark) for value in shape] or [mark]
    return mark


def _place_mark(cfg: Any, key: str, shape: Any, mark: str) -> bool:
    """``mark`` at ``key`` of ``cfg``, shaped as ``shape`` (`_shaped`: in
    each field of a dict or element of a list), added where ``cfg`` lacks
    it (a key a ``+x=...`` sweep appends).

    A dict is merged into the node, and a list takes its place, as Hydra
    writes each job's value of a swept key (``OmegaConf.update`` with
    ``merge=True``, which replaces a list whole): a key that another
    override puts in the dict (one swept, whose mark is placed before this
    one, or one set for every job) stays there, as it does in each job,
    whichever comes first in the overrides. Where the node's type forbids
    that (a field a dataclass types, ``model: Small``, takes no plain dict;
    a ``List[int]`` no text), the node is taken out first, from this
    config, which only resolves the sweep dir, and what a dict held is
    written back with the marks over it, so that they stand in an untyped
    node: a resolver given it then reads text where each job's holds its
    own value (a hash of ``to_container(resolve=True)`` of it is the same
    on every call), and a read of a field reads its mark.
    Where it cannot be taken out (from a list), or where its parent types
    what it is given too (an entry of a ``Dict[str, Opt]``), the marks are
    merged into it. A typed field that takes no text (``lr: float``,
    ``hydra.job.num``) gets it as an interpolation of that text
    (``oc.decode``), so that reading it fails, naming the mark; and a node
    that takes no form, that interpolation in its place: one mark, never
    none. True where only that last form, or none, placed the mark of a
    dict or list shape: an entry its parent types (a ``Dict[str, Opt]``'s,
    a ``List[Opt]``'s, which takes no text on OmegaConf 2.3) whose type
    takes no mark in its fields either (a frozen dataclass, or an empty
    dict keyed by ``int`` or an ``Enum``, in it), whose fields then hold a
    mark in none, or in some. False, though, where none did under a
    read-only parent (a field of a frozen dataclass: ``outer.opt`` of a
    frozen ``outer``). No job takes an override there either: Hydra
    refuses each with its own error, naming the read-only node, and the
    launch fails with it, as with a dir that reads no config. Counted, the
    key was refused instead, with advice to sweep its fields, which fails
    the same way (#451)."""
    from omegaconf import OmegaConf, open_dict, read_write

    decoded = f"${{oc.decode:'{mark}'}}"
    container = isinstance(shape, (dict, list))

    def write(value: Any, merge: bool = False, untype: bool = False) -> None:
        if not untype:
            OmegaConf.update(cfg, key, value, merge=merge, force_add=True)
            return
        parent, last, node = _take_out(cfg, key)
        if merge and OmegaConf.is_dict(node):
            try:
                held = OmegaConf.to_container(node, resolve=False)
            except Exception:  # noqa: BLE001 - unreadable: the marks alone stand
                pass
            else:
                value = _merged(held, value)
        try:
            OmegaConf.update(cfg, key, value, force_add=True)
        except Exception:
            # A parent that types each key it is given (`Dict[str, Opt]`)
            # refuses the plain dict there too: the node goes back, so that
            # the forms after this one merge the marks into it.
            with read_write(parent), open_dict(parent):
                parent[last] = node
            raise

    attempts = [lambda: write(_shaped(shape, mark), merge=container)]
    if container:
        attempts += [
            lambda: write(_shaped(shape, mark), merge=True, untype=True),
            lambda: write(_shaped(shape, decoded), merge=True),
        ]
    attempts.append(lambda: write(decoded))
    for attempt in attempts:
        try:
            attempt()
        except Exception:  # noqa: BLE001 - the next form, or none fits
            continue
        return container and attempt is attempts[-1]
    return container and not _parent_read_only(cfg, key)


def _parent_read_only(cfg: Any, key: str) -> bool:
    """Whether the node holding ``key`` in ``cfg`` is read-only (a frozen
    dataclass, or a node within one, which inherits the flag), as Hydra
    finds it when it applies a job's override of ``key``; False where
    ``cfg`` holds no such node."""
    from omegaconf import OmegaConf

    head = key.rpartition(".")[0]
    try:
        parent = OmegaConf.select(cfg, head) if head else cfg
    except Exception:  # noqa: BLE001 - no node to read a flag off
        return False
    return OmegaConf.is_config(parent) and bool(OmegaConf.is_readonly(parent))


def _merged(held: Any, marks: Any) -> Any:
    """``marks`` written over ``held``, as OmegaConf merges plain
    containers: a dict into a dict, key by key; anything else (a list
    too) replaces what it is written over."""
    if not (isinstance(held, dict) and isinstance(marks, dict)):
        return marks
    out = dict(held)
    for key, value in marks.items():
        out[key] = _merged(held[key], value) if key in held else value
    return out


def _take_out(cfg: Any, key: str) -> tuple[Any, str, Any]:
    """The node at ``key`` of ``cfg`` deleted from the dict holding it,
    whatever its type or flags (struct, read-only: a frozen dataclass's),
    so that what is written there next is untyped; returned with that dict
    and its key there, as what puts it back takes them: the node, or the
    text of an interpolation (which reading the node would resolve). Raises
    where the key's parent is no dict (a list element: deleting it would
    move the rest)."""
    from omegaconf import OmegaConf, open_dict, read_write

    head, _, last = key.rpartition(".")
    parent = OmegaConf.select(cfg, head) if head else cfg
    if not OmegaConf.is_dict(parent) or last not in parent.keys():
        raise KeyError(key)
    if OmegaConf.is_interpolation(parent, last):
        node = OmegaConf.to_container(parent, resolve=False)[last]
    else:
        node = parent[last]
    with read_write(parent), open_dict(parent):
        del parent[last]
    return parent, last, node


def names_group(
    loader: Any, name: str, *, config_name: str, overrides: Sequence[str]
) -> bool:
    """Whether ``name`` names a config group that Hydra's config ``loader``
    finds for a run of the config ``config_name`` with ``overrides``: in the
    ConfigStore, or on the search path the run gives it (a
    ``hydra.searchpath`` override among ``overrides``, or the config's
    own), which the loader asked alone does not search, on Hydra 1.3 or 1.4
    (#448). A group holding only groups is one, as the ConfigStore says."""
    # Hydra reads the search path from one override keyed exactly so; every
    # other override is left out, so one Hydra cannot parse is left to the
    # compose that reads it.
    searchpath = [
        o for o in overrides if o.partition("=")[0].strip() == "hydra.searchpath"
    ]
    return bool(
        loader.get_group_options(
            name, results_filter=None, config_name=config_name, overrides=searchpath
        )
    )


def search_path_plugins() -> bool:
    """Whether Hydra finds a ``SearchPathPlugin`` installed. Hydra adds the
    paths each one gives to every run's search path when it is set up, so
    a config group may be only on one of them, which only Hydra set up for
    the run can name (`names_group`), as for a ``hydra.searchpath``
    override (#464). The scan of Hydra's plugins is the one its first
    set-up in a process makes, which every launch makes."""
    from hydra.core.plugins import Plugins
    from hydra.plugins.search_path_plugin import SearchPathPlugin

    return bool(Plugins.instance().discover(SearchPathPlugin))


def _swept_keys(
    cfg: Any, swept: Sequence[Any], is_group: Callable[[str], bool]
) -> list[tuple[str, Any]]:
    """What each job of the sweep composed as ``cfg`` sets from its own
    overrides, given the sweep's swept overrides as Hydra parses them, each
    with the shape its value takes (`_shape`): the key of each swept
    parameter, and for a swept config group (``is_group``, `names_group`)
    the node it fills (its package, or its path) and, unless every value it
    sweeps is a dict, its ``hydra.runtime.choices`` entry: a dict on a
    group's key is merged into its node and chooses no option, so a sweep
    of dicts alone leaves the choice the same in every job (none, where
    `run()` lets it through: it refuses a dict on a group whose option is
    chosen).

    A parameter or a group's node is shaped as its default in ``cfg`` is,
    which the config fixes: a dict or a list, a mark in each field or
    element it declares (through a list, or an interpolation of another
    node, too), so that ``${oc.select:opt.lr,0}`` reads a mark, not its
    fallback; anything else, one mark. Shaped as the values swept, the
    mark of a dict would change with them (a grid extended, or reordered
    by ``shuffle()``), and a hash of it named another dir. A field the
    default does not declare, or any field of a dict swept where ``cfg``
    holds none (``+opt=...``, one mark), is absent here, as it is in the
    config Hydra's multirun resolves ``hydra.sweep.dir`` from, so a read of
    it that has a fallback takes it."""
    from hydra.core.override_parser.types import ChoiceSweep
    from omegaconf import OmegaConf

    def default(key: str) -> Any:
        try:
            return OmegaConf.select(cfg, key, throw_on_resolution_failure=False)
        except Exception:  # noqa: BLE001 - no default to take a shape from
            return None

    keys: list[tuple[str, Any]] = []
    for override in swept:
        name = override.key_or_group
        if is_group(name):
            values = override.value()
            if not (
                isinstance(values, ChoiceSweep)
                and all(isinstance(value, dict) for value in values.list)
            ):
                keys.append((f"hydra.runtime.choices.{name}", None))
            package = override.package
            if package and not package.startswith("_global_"):
                node = package
            elif not package:
                node = name.replace("/", ".")
            else:
                continue
            keys.append((node, _shape(default(node))))
        else:
            keys.append((name, _shape(default(name))))
    return keys


def _shape(node: Any, _within: frozenset[int] = frozenset()) -> Any:
    """Where a mark goes in a swept key's value, given its default ``node``
    in the sweep's config: a dict of the keys a dict node holds, or a list
    of the elements a list node holds, each shaped alike, and None (one
    mark) for anything else.

    A field holding an interpolation of another node (``s: ${sch}``) is
    shaped as that node, into which a dict swept in the job merges (its
    fields are declared, through it); one that calls a resolver is not
    called here, and is one mark, as is a field unset (``???``) or one that
    cannot be resolved. A node within itself (``a: {b: ${a}}``) is one
    mark there."""
    from omegaconf import DictConfig, ListConfig, OmegaConf

    if not isinstance(node, (DictConfig, ListConfig)) or id(node) in _within:
        return None
    try:
        written = OmegaConf.to_container(node, resolve=False)
    except Exception:  # noqa: BLE001 - nothing to take a shape from
        return None
    if not isinstance(written, (dict, list)):  # a node holding None
        return None
    within = _within | {id(node)}
    keys = list(written) if isinstance(written, dict) else range(len(written))
    shape = {}
    for key in keys:
        value = written[key]
        child = None
        if isinstance(value, (dict, list)) or (
            isinstance(value, str) and _reads_a_node_alone(value)
        ):
            try:
                child = node[key]
            except Exception:  # noqa: BLE001 - one mark
                child = None
        shape[key] = _shape(child, within)
    return shape if isinstance(written, dict) else [shape[key] for key in keys]


def _reads_a_node_alone(text: str) -> bool:
    """Whether ``text`` is an interpolation that reads config nodes and
    calls no resolver (``${sch}``), so that resolving it reads what it
    names and does nothing else."""
    nodes = _grammar_nodes(text)
    kinds = {type(node).__name__ for node in nodes or ()}
    return (
        "InterpolationNodeContext" in kinds
        and "InterpolationResolverContext" not in kinds
    )


def _unset_keys(node: Any, key: str) -> Iterator[str]:
    """The keys under ``key`` of a container (``OmegaConf.to_container``,
    unresolved) whose value is OmegaConf's missing-value marker, ``???``."""
    if isinstance(node, dict):
        for name, value in node.items():
            yield from _unset_keys(value, f"{key}.{name}")
    elif isinstance(node, list):
        for i, value in enumerate(node):
            yield from _unset_keys(value, f"{key}[{i}]")
    elif node == "???":
        yield key


def refuse_adaptive_sweeper(cfg: Any) -> None:
    """Raise when the sweep's config ``cfg`` chooses a sweeper that picks
    each next job from the results of the last (`ADAPTIVE_SWEEPERS`). Such
    a sweeper reads one number back from each job, where a mushin task
    returns a dict of metrics: with that dict it failed every trial and
    then raised that no trial had completed, and with a number the trials
    it picked ran (a point it picked twice ran twice), and run() then
    failed on the None it returns in place of its jobs' results. Read off
    the composed config, so a sweeper chosen by ``sweeper=``, a raw
    ``hydra/sweeper=`` override or the config's own defaults list is
    refused alike, before any job runs. A dry run composes no sweeper (it
    previews a sweep whose plugins are not installed where it runs), so
    it previews such a sweep, and its run is refused."""
    from omegaconf import OmegaConf

    target = OmegaConf.select(cfg, "hydra.sweeper._target_", default=None)
    name = ADAPTIVE_SWEEPERS.get(target)
    if name is None:
        return
    raise ValueError(
        f"run() cannot sweep with Hydra's {name} sweeper "
        f"(hydra/sweeper={name}): it picks each next job from the results of "
        "the last, reading one number back from each, while a mushin task "
        "returns a dict of metrics, and the jobs it picks form no grid for the "
        "dataset. Run the search as a step of its own, then sweep the points "
        "it finds with run(): see 'Hyperparameter search' in the workflows "
        "guide."
    )


def refuse_interpolated_output_subdir(cfg: Any) -> None:
    """Raise when the sweep's config ``cfg`` sets ``hydra.output_subdir``,
    the folder below each job's dir that Hydra writes the job's snapshot
    in, to an interpolation. Hydra resolves it in each job, so it may name
    a folder of each job's own (``.cfg_${hydra.job.num}``), while every
    reader of the sweep (a reload, a resume, `show`, `collect`) finds each
    job's snapshot, and so each cell whose record is lost, by the one
    folder the sweep's multirun.yaml names, read after the run without the
    job's config (`mushin._sweep_io.multirun_output_subdir`): there it
    names another folder (a clock, the environment, a swept value), or
    none (the job's number). run() succeeded, and every reader then raised.
    Read off the composed config, as written, before any job runs."""
    from omegaconf import OmegaConf

    hydra = cfg.get("hydra") if OmegaConf.is_dict(cfg) else None
    if not (
        OmegaConf.is_dict(hydra)
        and "output_subdir" in hydra
        and OmegaConf.is_interpolation(hydra, "output_subdir")
    ):
        return
    text = str(OmegaConf.to_container(hydra, resolve=False)["output_subdir"])
    kinds = {type(node).__name__ for node in _grammar_nodes(text) or ()}
    if not kinds & {"InterpolationNodeContext", "InterpolationResolverContext"}:
        return  # an escaped `\${`: a folder named as written
    raise ValueError(
        f"hydra.output_subdir={text!r} is an interpolation, which each job "
        "resolves for itself to name the folder it writes its Hydra snapshot "
        "in, while every reader of the sweep (a reload, a resume, show) finds "
        "each job's snapshot by the one folder the sweep's multirun.yaml "
        "names, read after the run without the job's config: there it names "
        "another folder (a clock, the environment, a swept value), or none "
        "(the job's number). Give hydra.output_subdir the folder's name as it "
        "is (Hydra's default is '.hydra'), or null for no snapshot."
    )


def refuse_sweeper_params(cfg: Any) -> None:
    """Raise when the sweep's config ``cfg`` sweeps a key through
    ``hydra.sweeper.params``, Hydra's own way to write a sweep into a config
    (a primary config's ``hydra: sweeper: params: {a: 3,4}``, or a
    ``hydra/sweeper`` option holding it): the basic sweeper launches each of
    its values, beside the overrides' axes. mushin reads a sweep's grid from
    its overrides (``hydra.overrides.task``, multirun.yaml's for a reader of
    its dir), which do not hold such an axis, so the values of each of its
    cells shared one cell of the dataset, its reload and `show`, which kept
    one value's result (``a: '3,4'`` beside ``b=1,2`` ran 4 jobs, and the
    dataset held 2 cells, a=3's lost), and `show` counted 2 cells done.
    Read off the composed config, before any job runs, as
    `refuse_adaptive_sweeper` reads it; a key it sets to one value is a
    fixed override, which every reader takes from the job's own config, and
    is left to run. So is a key the sweep's overrides set too (``a: 3,4``
    beside ``a=multirun([5, 6])``, or ``a=5``): the basic sweeper reads its
    ``params`` first and then the overrides, each in place of the one
    before it of the same key (`BasicSweeper.split_arguments`), so the
    override's values are the ones it launches, and the ones mushin reads.
    Of the same key as Hydra keys them (``get_key_element``): ``+a`` is
    not ``a``, and both are launched."""
    from hydra.core.override_parser.overrides_parser import OverridesParser
    from hydra.errors import OverrideParseException
    from omegaconf import OmegaConf

    params = OmegaConf.select(cfg, "hydra.sweeper.params", default=None)
    if not OmegaConf.is_dict(params) or not params:
        return
    parser = OverridesParser.create()
    # The keys the sweep's overrides set, as `Hydra.multirun` hands them to
    # its sweeper (``hydra.overrides.task``, unresolved); one Hydra cannot
    # parse fails there, with Hydra's error.
    task = OmegaConf.select(cfg, "hydra.overrides.task", default=None)
    overridden = set()
    for text in (
        OmegaConf.to_container(task, resolve=False) if OmegaConf.is_list(task) else ()
    ):
        try:
            parsed = parser.parse_overrides([str(text)])
        except OverrideParseException:
            continue
        overridden.update(override.get_key_element() for override in parsed)
    swept = []
    # Written as the basic sweeper writes them for its parser
    # (``BasicSweeper._parse_config``), read unresolved: a value Hydra
    # cannot parse fails there, with Hydra's error.
    for key, value in OmegaConf.to_container(params, resolve=False).items():
        text = f"{key}={value}"
        try:
            (override,) = parser.parse_overrides([text])
        except OverrideParseException:
            continue
        if override.is_sweep_override() and (
            override.get_key_element() not in overridden
        ):
            swept.append(text)
    if not swept:
        return
    keys = ", ".join(f"`{text.split('=', 1)[0]}`" for text in swept)
    raise ValueError(
        f"run() cannot sweep {keys} through `hydra.sweeper.params` "
        f"({', '.join(repr(text) for text in swept)}): it reads a sweep's grid "
        "from its overrides, so the values of each of its cells would share "
        "one cell of the dataset, its reload and `show`, and every result "
        "but one value's would be lost. Sweep it as a keyword of run() "
        "(`a=multirun([3, 4])`) or in `overrides=`, and leave "
        "`hydra.sweeper.params` empty."
    )


#: Hydra's own ``hydra.sweep.subdir``: each job's number names its dir, so
#: no two jobs of a sweep share one, and each is one level below its root.
DEFAULT_SUBDIR = "${hydra.job.num}"

#: Hydra's basic launcher, as a config's ``hydra.launcher._target_`` names
#: it: it runs each job in the driver's own process, so a job's dir
#: resolves there as it does in the driver. Every other launcher (mushin's
#: submitit launchers, joblib, ray, rq) runs it in a process of its own.
BASIC_LAUNCHER = "hydra._internal.core_plugins.basic_launcher.BasicLauncher"

#: The resolvers a job's dir may read and still resolve in the driver as in
#: the job's own process: Hydra's ``hydra`` (the job's config, which the
#: driver composes as the job does, but for the fields `_SET_IN_THE_JOB`
#: names), ``now`` (cached in the sweep's config, whose cache each job's
#: config copies) and Hydra 1.4's ``hydra_override_dirname`` (the job's
#: task overrides, but for those holding an interpolation, which it
#: resolves, or an ``element_resolver``, which it calls).
_READ_ALIKE = frozenset({"hydra", "now", "hydra_override_dirname"})

#: The fields of a job's ``hydra`` node its own process sets: the job's id
#: (the scheduler's, which the driver cannot know: it numbers the jobs, as
#: the basic launcher does) and where the job composes its config and runs.
_SET_IN_THE_JOB = frozenset(
    {
        ("hydra", "job", "id"),
        ("hydra", "runtime", "cwd"),
        ("hydra", "runtime", "output_dir"),
    }
)


def reads_job_process(job: Any) -> bool:
    """Whether the dir of the job whose config the driver composed as
    ``job`` (``hydra.sweep.dir`` and ``hydra.sweep.subdir``) may resolve
    otherwise in the job's own process than in the driver: through a
    resolver `_READ_ALIKE` does not name, a field of the ``hydra`` node
    `_SET_IN_THE_JOB` names, or a node either reaches, followed through the
    config as written (``OmegaConf.to_container(job, resolve=False)``) to
    what its value reads in turn, a relative one from the node that holds
    it. Anything the walk cannot follow may: a key read through an
    interpolation or an index, one the config does not hold, a value the
    grammar does not parse, an argument to ``hydra`` that is not a plain
    key. Nothing is resolved, so no resolver of the user's runs here."""
    import re

    from omegaconf import OmegaConf
    from omegaconf.errors import GrammarParseError
    from omegaconf.grammar.gen.OmegaConfGrammarParser import OmegaConfGrammarParser
    from omegaconf.grammar_parser import parse

    tree = OmegaConf.to_container(job, resolve=False)

    def raw(path: tuple[str, ...]) -> Any:
        node: Any = tree
        for part in path:
            if isinstance(node, dict) and part in node:
                node = node[part]
            elif isinstance(node, list) and part.isdigit() and int(part) < len(node):
                node = node[int(part)]
            else:
                raise KeyError(path)
        return node

    try:
        task_overrides = raw(("hydra", "overrides", "task"))
    except KeyError:
        return True
    pending = [("hydra", "sweep", "dir"), ("hydra", "sweep", "subdir")]
    seen: set[tuple[str, ...]] = set()
    while pending:
        path = pending.pop()
        if path in seen:
            continue
        seen.add(path)
        if path in _SET_IN_THE_JOB:
            return True
        try:
            value = raw(path)
        except KeyError:
            return True
        if isinstance(value, dict):
            pending.extend((*path, str(key)) for key in value)
            continue
        if isinstance(value, list):
            pending.extend((*path, str(i)) for i in range(len(value)))
            continue
        if not isinstance(value, str) or "${" not in value:
            continue
        try:
            contexts = [parse(value)]
        except GrammarParseError:
            return True
        while contexts:
            context = contexts.pop()
            contexts.extend(getattr(context, "getChildren", lambda: ())())
            if isinstance(context, OmegaConfGrammarParser.InterpolationResolverContext):
                name = context.resolverName().getText()
                if name not in _READ_ALIKE:
                    return True
                args = context.sequence()
                arg = "" if args is None else args.getText().strip()
                if name == "hydra":
                    if not re.fullmatch(r"[\w/-]+(\.[\w/-]+)*", arg):
                        return True
                    pending.append(("hydra", *arg.split(".")))
                elif name == "hydra_override_dirname":
                    if "element_resolver" in arg or any(
                        "${" in str(override) for override in task_overrides
                    ):
                        return True
                    pending.append(("hydra", "job", "config", "override_dirname"))
            elif isinstance(context, OmegaConfGrammarParser.InterpolationNodeContext):
                key = "".join(
                    part.getText() for part in list(context.getChildren())[1:-1]
                )
                dots = len(key) - len(key.lstrip("."))
                parts = tuple(key[dots:].split(".")) if key[dots:] else ()
                if "${" in key or "[" in key or "" in parts or dots > len(path):
                    return True
                pending.append((*path[: len(path) - dots], *parts) if dots else parts)
    return False


class JobDirs(NamedTuple):
    """Where the jobs of a sweep run, as `job_dirs` finds it."""

    #: ``hydra.sweep.subdir``, as written.
    subdir: str
    #: The sweep's dir, ``hydra.sweep.dir``, absolute.
    root: str
    #: Each job's overrides, as its sweeper writes them, and its dir, as
    #: ``run_job`` makes ``hydra.runtime.output_dir`` of it: absolute, each
    #: ``..`` and doubled separator folded away.
    jobs: list[tuple[list[str], str]]


def job_dirs(hydra: Any, cfg: Any) -> JobDirs | None:
    """Each job's dir in the sweep whose config ``Hydra.multirun`` has
    composed as ``cfg``, with ``hydra`` the Hydra that composed it, before
    it builds the sweeper: its jobs listed as Hydra's basic sweeper lists
    them (``split_arguments``, over ``hydra.sweeper.params`` and the task's
    overrides), each job's config composed and numbered as the basic
    launcher composes and numbers it (``load_sweep_config``), and its dir
    resolved as ``run_job`` resolves it, with that config installed as the
    HydraConfig: ``hydra.sweep.dir`` joined with ``hydra.sweep.subdir``,
    made absolute. The sweep's own dir is resolved first, so a
    ``${now:...}`` there holds one time in every job, as the jobs take it
    from the sweep config's cache. ``cfg`` is left as it was.

    None where the subdir is Hydra's own (`DEFAULT_SUBDIR`), which no two
    jobs share: a compose per job costs what the sweeper's own check of
    each job's config costs, again. None under another sweeper too, whose
    jobs are not known before it runs them.

    Under Hydra's basic launcher (`BASIC_LAUNCHER`) each job runs in this
    process, so its dir is what it resolves to here, and what composing a
    job or resolving its dir raises is raised, as the launch would raise it
    once the jobs before it had run. Under any other, a job resolves its
    dir in a process of its own, so this tells only where it would resolve
    alike: None where a job's dir may read that process (`reads_job_process`,
    checked before it is resolved, so no resolver of the user's runs here
    for it) or does not resolve here (an environment variable the job's
    process alone sets), for the job to resolve. The HydraConfig the process
    held is put back after, on an error too."""
    import copy

    from hydra._internal.core_plugins.basic_sweeper import BasicSweeper
    from hydra.core.hydra_config import HydraConfig
    from hydra.core.override_parser.overrides_parser import OverridesParser
    from hydra.errors import HydraException
    from omegaconf import OmegaConf, open_dict
    from omegaconf.errors import OmegaConfBaseException

    if OmegaConf.select(cfg, "hydra.sweeper._target_") != BASIC_SWEEPER:
        return None
    subdir = OmegaConf.to_container(cfg.hydra.sweep, resolve=False).get("subdir")
    if subdir == DEFAULT_SUBDIR:
        return None
    loader = hydra.config_loader
    params = OmegaConf.select(cfg, "hydra.sweeper.params")
    arguments = [
        f"{key}={value}"
        for key, value in (
            {} if params is None else OmegaConf.to_container(params, resolve=True)
        ).items()
    ]
    arguments += OmegaConf.to_container(cfg.hydra.overrides.task, resolve=False)
    parsed = OverridesParser.create(config_loader=loader).parse_overrides(arguments)
    (listed,) = BasicSweeper.split_arguments(parsed, None)
    # The sweep's config is installed as Hydra 1.4's multirun installs it
    # for its sweeper and launcher, but a copy: Hydra's `set_config` makes
    # the ``hydra`` node it is given read-only, and 1.4's multirun writes
    # ``hydra.mode`` into the config it composed once this has read it. The
    # copy holds the config's resolver cache, which each job's config takes
    # (`load_sweep_config`), as the jobs of the launch take the config's.
    sweep = copy.deepcopy(cfg)
    in_process = OmegaConf.select(cfg, "hydra.launcher._target_") == BASIC_LAUNCHER
    hydra_config = HydraConfig.instance()
    callers_cfg = hydra_config.cfg
    try:
        hydra_config.set_config(sweep)
        root = os.path.abspath(str(OmegaConf.select(sweep, "hydra.sweep.dir")))
        jobs = []
        for num, overrides in enumerate(listed):
            job = loader.load_sweep_config(sweep, list(overrides))
            with open_dict(job):
                job.hydra.job.id = str(num)
                job.hydra.job.num = num
            if not in_process and reads_job_process(job):
                return None
            hydra_config.set_config(job)
            where = os.path.join(
                str(OmegaConf.select(job, "hydra.sweep.dir")),
                str(OmegaConf.select(job, "hydra.sweep.subdir")),
            )
            jobs.append((list(overrides), os.path.abspath(where)))
    except (HydraException, OmegaConfBaseException):
        if in_process:
            raise
        return None
    finally:
        hydra_config.cfg = callers_cfg
    return JobDirs(str(subdir), root, jobs)


@contextlib.contextmanager
def _reading_the_sweep_config(
    hydra: Any,
    noted: LaunchLogging,
    check_dirs: Callable[[JobDirs], None] | None = None,
) -> Iterator[None]:
    """``hydra`` (the Hydra `initialized` made) reading the sweep's config
    as ``Hydra.multirun`` composes it, before it builds the sweeper: noting
    in ``noted`` what that config's logging configures (`LaunchLogging.note`),
    for `_callers_logging` to leave as new loggers once the launch is over,
    refusing a sweeper run() cannot take (`refuse_adaptive_sweeper`), a
    sweep it cannot read (`refuse_sweeper_params`) and a snapshot folder its
    readers cannot find (`refuse_interpolated_output_subdir`), and handing
    ``check_dirs`` where its jobs will run (`job_dirs`), to refuse a layout
    before any job runs.

    Read off the config ``multirun`` composes, through its own
    ``compose_config``, rather than composed a second time, which would
    cost each run() about as much again (and repeat what composing warns).
    The attribute that does it lasts only until that call: a launcher that
    sends Hydra's state to its jobs (joblib's) then sends this Hydra as it
    was made. A Hydra whose multirun composed some other way would note
    nothing, and leave such a logger as the launch set it;
    tests/test_regressions_launchers_misc.py fails on it.

    Under Hydra's basic launcher, a job whose config does not compose, or
    whose dir does not resolve (an unset environment variable), fails the
    launch with Hydra's or OmegaConf's own error before any job runs, as
    the launch would fail on it once the jobs before it had run. Under
    another launcher it is left to its job (`job_dirs`)."""
    compose = hydra.compose_config

    def compose_reading(*args: Any, **kwargs: Any) -> Any:
        vars(hydra).pop("compose_config", None)
        cfg = compose(*args, **kwargs)
        noted.note(cfg)
        refuse_adaptive_sweeper(cfg)
        refuse_interpolated_output_subdir(cfg)
        refuse_sweeper_params(cfg)
        if check_dirs is not None:
            dirs = job_dirs(hydra, cfg)
            if dirs is not None:
                check_dirs(dirs)
        return cfg

    hydra.compose_config = compose_reading
    try:
        yield
    finally:
        vars(hydra).pop("compose_config", None)


class LaunchLogging:
    """What a sweep's logging configures, as Hydra's ``configure_log``
    reads its composed config (`LaunchLogging.note`), for
    `_callers_logging` to undo once the launch is over.

    ``loggers`` maps each logger the config names to whether a
    ``logging.config.dictConfig`` configures it: the keys of
    ``hydra.hydra_logging.loggers`` and ``hydra.job_logging.loggers``
    (True), and those ``hydra.verbose`` only sets to DEBUG (False; a name,
    or a list of them; ``true`` means the root logger, which every launch
    configures). ``disables_existing`` is whether either config, given to
    ``dictConfig``, disables every logger that exists then: its
    ``disable_existing_loggers``, True where it names none, as
    ``dictConfig`` reads it (Hydra's ``disabled`` logging sets it; a
    config whose ``root`` is null is not given to ``dictConfig``, and an
    ``incremental`` one disables nothing)."""

    def __init__(self) -> None:
        self.loggers: dict[str, bool] = {}
        self.disables_existing = False

    def note(self, cfg: Any) -> None:
        """Add what the composed config ``cfg`` configures. A value that
        does not resolve configures nothing: Hydra fails on it first."""
        from omegaconf import OmegaConf

        try:
            verbose = OmegaConf.select(cfg, "hydra.verbose")
        except Exception:  # noqa: BLE001 - fails Hydra's configure_log first
            verbose = None
        if isinstance(verbose, str):
            self.loggers.setdefault(verbose, False)
        elif OmegaConf.is_list(verbose):
            for name in verbose:
                self.loggers.setdefault(str(name), False)
        for key in ("hydra.hydra_logging", "hydra.job_logging"):
            # Each field as `dictConfig` reads it, selected alone: the
            # handlers' fields read each job's own (its log file's path).
            try:
                if OmegaConf.select(cfg, f"{key}.root") is None:
                    continue
                loggers = OmegaConf.select(cfg, f"{key}.loggers")
                incremental = OmegaConf.select(cfg, f"{key}.incremental", default=False)
                disables = OmegaConf.select(
                    cfg, f"{key}.disable_existing_loggers", default=True
                )
            except Exception:  # noqa: BLE001 - fails Hydra's configure_log first
                continue
            if OmegaConf.is_dict(loggers):
                for name in loggers:
                    self.loggers[str(name)] = True
            if disables and not incremental:
                self.disables_existing = True


def omegaconf_yaml_loader_factory() -> Any:
    """OmegaConf 2.2-2.3's private ``get_yaml_loader``, which the fast
    hydra.yaml read (`mushin._hydra_yaml`) models, or None. OmegaConf 2.4.1
    moved it to ``omegaconf._yaml`` and rewrote it (it parses with libyaml,
    and limits alias expansion); the fast read does not model that one, so
    every file goes to `yaml_config`. That is about 8 ms a hydra.yaml
    there, against about 2 ms for the fast read on 2.3 (and 10 ms for
    ``OmegaConf.load`` on 2.3): modelling 2.4.1's loader would win it back."""
    try:
        from omegaconf import _utils

        _utils.get_yaml_loader  # noqa: B018 - absent on 2.4.1
    except (ImportError, AttributeError):
        return None
    # Its tables are the fast read's, so it reads a Path's tag as the
    # loader does once patched.
    patch_yaml_loader_for_paths()
    return _utils.get_yaml_loader


#: The node limit mushin passes when it reads back a YAML file of a sweep, on
#: OmegaConf 2.4.1 and later. OmegaConf's default (10,000 nodes) refuses a
#: config that merely holds a long list, so a sweep that ran could not be
#: reloaded. A number, not None: OmegaConf applies its alias-expansion ratio
#: check only under a limit, and a sweep dir may come from elsewhere (the MCP
#: server reads such dirs).
YAML_READ_NODE_LIMIT = 10_000_000

#: The variable through which a user sets OmegaConf's node limit (2.4.1 on).
NODE_LIMIT_ENV = "OMEGACONF_MAX_YAML_EXPANDED_NODES"


#: OmegaConf 2.4.1's bound on what YAML aliases may expand a document to,
#: which mushin applies itself where OmegaConf applies none (2.2-2.3,
#: `check_yaml_nesting`): past `YAML_ALIAS_MIN_NODES` nodes, at most
#: `YAML_ALIAS_RATIO` times the nodes the document holds, and never past
#: `YAML_READ_NODE_LIMIT`. Unbounded, a 311-byte multirun.yaml of nested
#: aliases ("billion laughs") took OmegaConf 2.3 nine seconds to read, ten
#: times longer for each 59 bytes more, and `show` with it. Hydra writes an
#: alias only where a config holds one object twice (a Path), which expands
#: a document by a few nodes each, so no file of a sweep comes near either.
YAML_ALIAS_RATIO = 100
YAML_ALIAS_MIN_NODES = 1_000


#: A YAML file nested deeper than this is refused with RecursionError before
#: OmegaConf reads it. OmegaConf builds a config by recursion and raises
#: RecursionError past about 80 levels of mappings (110 of lists), on every
#: version mushin supports; but OmegaConf 2.4.1 first composes the file in C,
#: which on a file nested some 30,000 levels deep crashes the process
#: (SIGSEGV) instead. So the error is the one OmegaConf gives, without the
#: crash, for a file of any depth. Below the 1,000 levels from which libyaml
#: 0.2.6 (PyYAML 6.0.4) refuses nesting itself (`check_yaml_nesting`).
YAML_MAX_NESTING = 500


class YamlReadError(ValueError):
    """A YAML file of a sweep that no config can be built from: bytes that
    are not UTF-8, text that does not parse, a value its tag cannot
    construct, a document nested deeper than `YAML_MAX_NESTING`, or a
    document whose top is a scalar rather than a mapping or a list. Raised
    by `load_yaml` and the hydra.yaml readers (`mushin._hydra_yaml`) from
    the error that refused the file (its ``__cause__``), so a caller that
    reads a sweep dir catches exactly ``(OSError, YamlReadError)``: the
    file could not be read, or what it holds is not a config. The parsers'
    own errors are of any type (an ``IndexError`` for an empty ``!!int``
    tag, an ``AttributeError`` for a malformed ``!!timestamp``). Raised too
    by the readers of a sweep's multirun.yaml (`mushin._sweep_io`'s
    `read_multirun`, `multirun_output_subdir`, `multirun_task`) for a config
    that is not the one Hydra writes for a sweep: no ``hydra`` node, part
    of one, no grid, or a snapshot folder that does not resolve."""


def load_yaml(path: Any) -> Any:
    """The config the YAML file at ``path`` holds, as ``OmegaConf.load``
    reads it (as hydra-zen's ``load_from_yaml`` called it): a ``DictConfig``,
    or a ``ListConfig`` for a top-level list; but a string OmegaConf writes
    unquoted that its loader reads as a float (``1.0_e5``) is read as the
    string it is (`_omegaconf_loader`).

    The file is read once (an ``OSError`` there is raised as it is: the
    only one this raises), then `yaml_config` builds the config from those
    bytes, which raises `YamlReadError` for anything that is not one."""
    from pathlib import Path

    return yaml_config(Path(path).read_bytes(), path)


def yaml_unkept(
    values: Iterable[str], keys: Iterable[str]
) -> tuple[dict[str, Any], dict[str, Any]]:
    """``{string: what it reads back as}`` for each string of ``values``,
    held as a config's value, and (the second dict) of ``keys``, held as a
    dict's key, that a sweep's YAML files do not give back as itself: written as Hydra writes a
    config (``OmegaConf.to_yaml``) and read as mushin reads one back
    (`yaml_config`), as written (interpolations unresolved). A string
    holding ``${`` is written as its text (`as_config_text`), which holds
    every character it does, and compared as that text.

    Asked of the installed OmegaConf, whose writer differs between releases:
    2.3 writes U+0085 (NEXT LINE) in a quoted string as a line break, which
    its reader folds into a space, where 2.4.1 writes it escaped."""
    from omegaconf import OmegaConf

    values, keys = list(dict.fromkeys(values)), list(dict.fromkeys(keys))
    if not values and not keys:
        return {}, {}
    # Each key in a mapping of its own: two that read back as one key would
    # make one mapping a duplicate key, which OmegaConf's reader refuses.
    written = {
        "values": [as_config_text(v) for v in values],
        "keys": [{as_config_text(k): 0} for k in keys],
    }
    read = OmegaConf.to_container(
        yaml_config(
            OmegaConf.to_yaml(written).encode("utf-8"),
            "<a probe of the YAML round trip>",
        ),
        resolve=False,
    )
    as_values = {
        string: back
        for string, back in zip(values, read["values"], strict=True)
        if not (isinstance(back, str) and back == as_config_text(string))
    }
    as_keys = {
        string: back
        for string, (back,) in zip(keys, read["keys"], strict=True)
        if not (isinstance(back, str) and back == as_config_text(string))
    }
    return as_values, as_keys


def yaml_config(data: bytes, where: Any) -> Any:
    """The config the YAML text ``data`` holds, read from ``where`` (a path,
    named in errors): `load_yaml` on bytes already read.

    Read as ``OmegaConf.load`` reads a file (UTF-8, universal newlines),
    parsed by OmegaConf's own loader (`yaml_data`, which reads back as
    written a string OmegaConf's loader would read as a float) and built by
    ``OmegaConf.create``, as ``OmegaConf.load`` builds it; with
    `YAML_READ_NODE_LIMIT` on an OmegaConf that limits nodes, unless the
    user set ``OMEGACONF_MAX_YAML_EXPANDED_NODES``, which then decides; a
    ``pathlib`` path written on Python 3.13 read back
    (`patch_yaml_loader_for_paths`). A file nested deeper than
    `YAML_MAX_NESTING` is refused before OmegaConf reads it, and so is one
    whose top is no mapping or list (`_not_a_container`): a scalar, which
    OmegaConf reads as YAML text again when it is a string (``"just a
    string"`` becomes ``{'just a string': None}``) and refuses with an
    ``OSError`` when it is a number, though nothing failed to read; or no
    document at all (an empty file, a null), which OmegaConf reads as an
    empty config, though no file of a sweep is written empty: one cut short
    while it was written reads as nothing, not as a config. Every such
    failure, and any error from the parse, is raised as `YamlReadError`
    from it; a ``MemoryError`` is raised as it is."""
    from omegaconf import OmegaConf

    # `_read_yaml` has refused a file whose top is no mapping or list, so
    # what the parse gives is one, which `OmegaConf.load` hands to
    # `OmegaConf.create`, as here (its node limit bounds only the parse).
    return _read_yaml(data, where, lambda text: OmegaConf.create(_parsed(text)))


def yaml_data(data: bytes, where: Any) -> Any:
    """The values the YAML text ``data`` holds (dicts, lists and scalars),
    as ``OmegaConf.load`` parses them before it builds a config from them:
    for a reader that serves a file OmegaConf will not build a config from.
    OmegaConf 2.4.1 refuses one whose mapping holds keys equal only as text
    (``1`` beside ``"1"``), which OmegaConf 2.3 builds, so Hydra 1.3 writes
    such a config (the MCP server serves it without those keys).

    Parsed by OmegaConf's own loader, with `yaml_config`'s checks and node
    limit, and refused as `yaml_config` refuses: `YamlReadError`, or a
    ``MemoryError`` as it is."""
    return _read_yaml(data, where, _parsed)


def _parsed(text: str) -> Any:
    """The values the YAML ``text`` holds, parsed by `_omegaconf_loader`."""
    import io

    import yaml

    return yaml.load(io.StringIO(text), Loader=_omegaconf_loader())


def _omegaconf_loader() -> Any:
    """The YAML loader ``OmegaConf.load`` parses with, as `yaml_config` has
    it parse: OmegaConf 2.2-2.3's (``omegaconf._utils``, taught pathlib's
    tags by `patch_yaml_loader_for_paths`), or 2.4.1's (the one
    ``omegaconf.omegaconf`` imported from ``omegaconf._yaml``) under
    `YAML_READ_NODE_LIMIT` unless the user set
    ``OMEGACONF_MAX_YAML_EXPANDED_NODES``, which it then reads.

    But it reads a plain scalar that OmegaConf's dumper writes, unquoted,
    only for a string as that string (`_written_bare`). OmegaConf's loader
    adds a float pattern of its own, wider than what its dumper quotes (a
    string that ``float()`` or PyYAML's YAML 1.1 resolvers read as no
    string): ``'1.0_e5'``, ``'2.5_e3'`` are written bare and were read back
    as 100000.0 and 2500.0, so a reload's configs, ``load_experiment`` and
    `mushin.show` held a float where the task was given that string. A float
    OmegaConf writes is never such text (PyYAML writes it as ``repr`` gives
    it, with a signed exponent), so every float reads as before."""
    from omegaconf import omegaconf

    if _load_takes_node_limit():
        if os.environ.get(NODE_LIMIT_ENV) is None:
            loader = omegaconf.get_yaml_loader(
                max_yaml_expanded_nodes=YAML_READ_NODE_LIMIT
            )
        else:
            loader = omegaconf.get_yaml_loader()
    else:
        factory = omegaconf_yaml_loader_factory()
        loader = omegaconf.get_yaml_loader() if factory is None else factory()
    return _reading_strings_as_written(loader)


#: PyYAML's tags of a float and of a string.
_FLOAT_TAG = "tag:yaml.org,2002:float"
_STR_TAG = "tag:yaml.org,2002:str"


def _reading_strings_as_written(loader: type) -> type:
    """``loader`` (a class OmegaConf made), but reading as a string a plain
    scalar it resolves as a float where OmegaConf's dumper writes a string
    so (`_written_bare`). ``resolve`` is the one method PyYAML's pure-Python
    and libyaml composers both ask a scalar's tag of."""

    class Loader(loader):  # type: ignore[valid-type, misc]
        def resolve(self, kind: Any, value: Any, implicit: Any) -> Any:
            tag = super().resolve(kind, value, implicit)
            if tag == _FLOAT_TAG and isinstance(value, str) and _written_bare(value):
                return _STR_TAG
            return tag

    return Loader


@functools.lru_cache(maxsize=1024)
def _written_bare(text: str) -> bool:
    """Whether OmegaConf's dumper (`OmegaConf.to_yaml`, as Hydra writes a
    config) writes the string ``text`` as this very text, unquoted. It
    quotes a string that ``float()`` reads (both 2.3 and 2.4.1), so such
    text is left to the loader without writing it."""
    from omegaconf import OmegaConf

    try:
        float(text)
    except ValueError:
        return OmegaConf.to_yaml({"v": text}) == f"v: {text}\n"
    return False


def _read_yaml(data: bytes, where: Any, parse: Callable[[str], Any]) -> Any:
    """``parse`` (`yaml_config`'s, or `yaml_data`'s) of ``data``, decoded as
    ``OmegaConf.load`` decodes a file, once `yaml_config`'s checks pass;
    their failures and ``parse``'s errors raised as `YamlReadError`."""
    import io

    patch_yaml_loader_for_paths()
    try:
        # As `open(path, encoding="utf-8")` reads, which OmegaConf.load uses:
        # a decoding error is the file's content, not its read.
        text = io.TextIOWrapper(io.BytesIO(data), encoding="utf-8").read()
        # OmegaConf 2.4.1 and later bound alias expansion themselves, as
        # the user configures them (`NODE_LIMIT_ENV`); 2.2-2.3 do not.
        check_yaml_nesting(text, where, aliases=not _load_takes_node_limit())
        top = _not_a_container(text)
        if top is None:
            return parse(text)
    except MemoryError:
        raise
    except Exception as e:
        raise YamlReadError(f"{where}: not a config ({type(e).__name__}: {e})") from e
    raise YamlReadError(f"{where}: not a config: {top}, not a mapping or a list")


def _not_a_container(text: str) -> str | None:
    """What ``text`` holds when its first document's top is not a mapping
    or a list: a scalar (or an alias), or no document at all; else None.
    Asked of both of PyYAML's parsers, libyaml's (which OmegaConf 2.4.1
    reads with) and its own (OmegaConf 2.3's), which differ on text such as
    a tab before a value; each reads events only up to that first node. A
    parser that fails before it says nothing here: the reader raises its
    own error, or reads with the other parser, which answered."""
    import yaml

    empty = False
    loaders = [getattr(yaml, "CBaseLoader", None), yaml.BaseLoader]
    for loader in filter(None, loaders):
        try:
            for event in yaml.parse(text, Loader=loader):
                if isinstance(event, yaml.ScalarEvent):
                    return f"its top is the scalar {event.value!r}"
                if isinstance(event, yaml.AliasEvent):
                    return f"its top is the alias *{event.anchor}"
                if isinstance(event, yaml.NodeEvent):
                    break
            else:  # the stream ended before any node
                empty = True
        except yaml.YAMLError:
            continue
    return "it holds no YAML document" if empty else None


def check_yaml_nesting(text: str, where: Any, *, aliases: bool = False) -> None:
    """Raise RecursionError if ``text``'s first document nests deeper than
    `YAML_MAX_NESTING`. Counts YAML's events, which libyaml's parser produces
    without recursing, so the check itself cannot overflow. It stops where
    the reader would: at text libyaml cannot parse, and at a second
    document; the reader raises its own error for either. Text that nests
    too deep before such an error is refused here first.

    With ``aliases`` (for OmegaConf 2.2-2.3, which bound no alias
    expansion), also raise ValueError, as OmegaConf 2.4.1 refuses such a
    document, for one whose aliases expand it beyond `YAML_ALIAS_RATIO`
    times its own nodes (past `YAML_ALIAS_MIN_NODES`) or beyond
    `YAML_READ_NODE_LIMIT` nodes. The count is of the events, so the check
    costs what the text's size does, whatever the aliases would expand it
    to. Text libyaml cannot parse is then counted again with PyYAML's own
    parser, which those OmegaConfs read with, and which takes some text
    libyaml refuses (a tab before a value): stopping at libyaml's error
    would leave the aliases after it uncounted."""
    import yaml

    c_loader = getattr(yaml, "CBaseLoader", None)
    loaders = [c_loader or yaml.BaseLoader]
    if aliases and c_loader is not None:
        loaders.append(yaml.BaseLoader)
    for loader in loaders:
        try:
            _count_yaml_events(text, where, loader, aliases)
            return
        except yaml.YAMLError as e:
            # libyaml 0.2.6 (PyYAML 6.0.4) refuses nesting from 1,000 levels
            # with an error of its own, which its scanner can raise before
            # yielding any event counted; it means the same as the limit.
            if "maximum nesting depth" in str(e):
                raise RecursionError(
                    f"{where}: YAML nested more than {YAML_MAX_NESTING} levels "
                    "deep, deeper than OmegaConf can build a config"
                ) from e


def _count_yaml_events(text: str, where: Any, loader: Any, aliases: bool) -> None:
    """`check_yaml_nesting`'s count of ``text``'s first document, parsed by
    ``loader``'s parser; its parse errors propagate."""
    import yaml

    opening = (yaml.MappingStartEvent, yaml.SequenceStartEvent)
    closing = (yaml.MappingEndEvent, yaml.SequenceEndEvent)
    depth = documents = 0
    # The nodes the document holds (`own`) and the nodes it expands to
    # (`expanded`, each alias counted as the whole node it names); the
    # expanded size of each anchored node, once it has closed; and, for
    # each open collection, its anchor and the count it opened at.
    own = expanded = 0
    sizes: dict[str, int] = {}
    open_nodes: list[tuple[str | None, int]] = []

    def refuse(why: str) -> None:
        raise ValueError(f"{where}: {why}, which OmegaConf 2.4.1 refuses too")

    for event in yaml.parse(text, Loader=loader):
        if isinstance(event, yaml.DocumentStartEvent):
            # The reader takes one document and refuses a second with its
            # own error, before composing anything past it.
            documents += 1
            if documents > 1:
                break
        elif isinstance(event, opening):
            depth += 1
            if depth > YAML_MAX_NESTING:
                raise RecursionError(
                    f"{where}: YAML nested more than {YAML_MAX_NESTING} "
                    "levels deep, deeper than OmegaConf can build a config"
                )
            own += 1
            expanded += 1
            open_nodes.append((event.anchor, expanded - 1))
        elif isinstance(event, closing):
            depth -= 1
            anchor, start = open_nodes.pop()
            if anchor is not None:
                sizes[anchor] = expanded - start
        elif isinstance(event, yaml.ScalarEvent):
            own += 1
            expanded += 1
            if event.anchor is not None:
                sizes[event.anchor] = 1
        elif aliases and isinstance(event, yaml.AliasEvent):
            # An alias of no anchor, or of its own (a cyclic tree), counts as
            # one node: the reader raises its own error for either
            # (RecursionError for the cycle, at once).
            expanded += sizes.get(event.anchor, 1)
            if expanded > YAML_READ_NODE_LIMIT:
                refuse(
                    f"YAML aliases expand the document past {YAML_READ_NODE_LIMIT} nodes"
                )
    if (
        aliases
        and expanded > YAML_ALIAS_MIN_NODES
        and expanded > own * YAML_ALIAS_RATIO
    ):
        refuse(
            f"YAML aliases expand the document from {own} nodes to "
            f"{expanded}, more than {YAML_ALIAS_RATIO} times as many"
        )


@functools.cache
def _load_takes_node_limit() -> bool:
    import inspect

    from omegaconf import OmegaConf

    try:
        return "max_yaml_expanded_nodes" in inspect.signature(OmegaConf.load).parameters
    except (TypeError, ValueError):
        return False
