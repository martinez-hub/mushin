# Copyright 2023, MASSACHUSETTS INSTITUTE OF TECHNOLOGY
# SPDX-License-Identifier: MIT
"""Primitives for kill-durable, resumable sweeps: the per-cell status sidecar,
best-effort checkpoint discovery, and the ResumeContext handed to a task that
opts in via a ``mushin_resume`` parameter (see the resume-hardening design)."""

from __future__ import annotations

import contextlib
import contextvars
import functools
import hashlib
import itertools
import json
import re
import sys
import time
import weakref as _weakref
from dataclasses import dataclass
from pathlib import (
    Path,
    PosixPath,
    PurePath,
    PurePosixPath,
    PureWindowsPath,
    WindowsPath,
)
from typing import Any

from ._console import warn_best_effort
from ._sweep_io import _atomic_write_json, _json_normalize, exact_json

STATUS_FILE = "mushin_cell_status.json"


@dataclass(frozen=True)
class ResumeContext:
    """Handed to a task that declares a ``mushin_resume`` parameter.

    Attributes
    ----------
    dir : Path | None
        The cell's working directory (already the cwd when the task runs).
    is_resume : bool
        True when a prior attempt of the SAME combo left artifacts here.
    last_ckpt : Path | None
        The newest checkpoint in ``dir`` that is this cell's own, or None. One
        another cell left in ``dir`` before this cell took it over (a sweep
        over another grid in the same ``working_dir``) is not, nor is one this
        cell wrote under another config, task code or project code the task
        reaches (a resume after one of them changed), nor one an earlier run
        wrote when this run cannot show it is under the same (its config has
        no fingerprint, or its task no source where that run's had; a requeue
        of the same run is handed it): ``is_resume`` can then be True while
        this is None.
    attempt : int
        1 on the first run; increments on each re-execution of this combo.

    Notes
    -----
    In a job of several tasks (``tasks_per_node > 1``, a multi-node DDP
    job), every task gets the context its first task (global rank 0)
    decided, which that task records in the cell's 'running' record; the
    other tasks write no record of the cell.
    """

    dir: Path | None
    is_resume: bool
    last_ckpt: Path | None
    attempt: int


def write_cell_status(
    cell_dir,
    *,
    status: str,
    combo: dict[str, Any],
    attempt: int,
    config_hash: str | None = None,
    code_hash: str | None = None,
    code_deps: dict | None = None,
    job_num: int | None = None,
    choices: dict[str, str | None] | None = None,
    budget_id: str | None = None,
    run_id: str | None = None,
    job_id: str | None = None,
    metrics: str | None = None,
    no_metrics: bool = False,
    submitit: dict | None = None,
    restart: int = 0,
    is_resume: bool | None = None,
    last_ckpt: str | None = None,
    reused: str | None = None,
    overrides: list[str] | None = None,
    legacy: bool = False,
) -> None:
    """Atomically write this cell's status sidecar into its own dir. Every
    record holds ``format``, `RECORD_FORMAT`: one writer per cell attempt.
    Every record but one written with ``legacy``: a cell that runs no
    attempt (``sample=`` left it out, or the budget ran out) whose record
    keeps the fingerprints of an earlier record of the cell with no format
    (`workflows._kept_fingerprint`). That record may be from before mushin
    took fingerprints, so one it lacks says nothing of its run
    (`lacked_fingerprints`), and the skipped record, which holds no more
    than it did, says no more either: its checkpoints go on as they would
    have from it.

    ``job_num`` and ``choices`` are the Hydra job number and config-group
    choices the job's hydra.yaml also records. Written when both are known
    (inside a Hydra multirun job) and are what Hydra writes (the rule the
    reader applies, so nothing is recorded that a reload would then reject),
    never one without the other, they let a reload sort the cells and key
    config-group axes without parsing hydra.yaml, which is most of a reload's
    time; see ``sidecar_state``.

    ``budget_id`` names the run whose ``max_total_seconds`` budget the cell
    started under; the runner records it with 'running', so a cell that a
    scheduler requeues after the deadline is known to have started before
    it.

    ``run_id`` names the ``run()`` that wrote the record and ``job_id`` the
    job it ran in (Hydra's ``job.id``, which a submitit launcher sets to the
    scheduler's id), and ``metrics``, for a completed cell, is the digest of
    the metrics file that attempt wrote when the file holds its result whole
    (no value written as its text). A launcher that finds a job ended without a result
    tells by ``run_id`` and the combo whether the cell's record is that
    job's own, and can then take a completed record's metrics file, if it is
    still the one the record names, as the job's result (#345).

    ``code_deps`` is the record of the project code the attempt runs
    (`cell_project_record`): what a resume compares a completed cell's result
    with, and what the next attempt compares the checkpoints beside any record
    with (`_same_fingerprint`), so the runner passes it with every status. A
    record of an attempt that did not complete also keeps the entries of the
    record it replaces that ``code_deps`` lacks, where that record's
    checkpoints go on under this one: the code they were written under is
    what the next attempt must not have changed (a file only one of the
    processes imports, a job that died before it could say what it ran). A
    completed cell's record names the code of its own attempt alone, which its
    ``cache_dir`` entry is keyed on.

    ``no_metrics`` marks a completed cell whose task returned None, so it
    wrote no metrics file: a reload gives it no metrics instead of looking
    for the file (#364).

    ``submitit`` names the submitit job the cell ran in (#345): its
    ``job_id``, its ``logs`` folder (each task's ``<id>_<task>_log.out``
    and ``.err``), and its ``host`` and SLURM ``partition`` when known. It
    is written only in that shape, each value a non-empty string, so a
    malformed one carried from an older record is dropped.

    ``restart`` is how often the scheduler restarted the job
    (``SLURM_RESTART_COUNT``), written when it did: with ``run_id``,
    ``job_id`` and ``job_num`` it names the attempt (`attempt_identity`; a
    requeue keeps the job's id). ``is_resume`` and ``last_ckpt`` (the
    checkpoint's path, relative to the cell's dir) are the resume context the
    attempt's first task decided, which the job's other tasks adopt
    (`build_resume_context`).

    ``reused``, for a completed cell whose result this attempt took rather
    than computed, says where from: ``"resume"`` (an earlier record of the
    cell) or ``"cache"`` (a ``cache_dir`` entry). A job that fails such a
    cell (a task of several died) then leaves that result where it was:
    this attempt did not write the cache entry (`_TaskRunner._remove_cache_entry`).

    ``overrides`` are the job's own overrides as its sweeper wrote them
    (Hydra's ``hydra.overrides.task``, which the job's snapshot holds too,
    in ``overrides.yaml``), written when they are a list of strings: they
    place the cell on an axis whose element its record's value does not
    name (a dict merged into its key's default, an element each job
    resolved for itself) when its snapshot is lost, or was never written
    (``hydra.output_subdir=null``), so a reload reads the cell by its record
    (#465)."""

    payload: dict[str, Any] = {
        "status": status,
        # A copy, NaN tagged: a null is a swept None (#355).
        "combo": _json_normalize(combo, tag_nan=True),
        "attempt": int(attempt),
    }
    if not legacy:
        # One writer per cell attempt (`RECORD_FORMAT`).
        payload["format"] = RECORD_FORMAT
    # The combo as the job received it, where its JSON form above is not:
    # a dict keyed by numbers keeps its keys there only as text. A reload
    # that reads a cell's value from its record (its snapshot lost, or a
    # value the driver cannot resolve, `${hydra:...}`) reads it from here
    # (`workflows._record_combo`); the combo stays the key every reader
    # matches cells by.
    exact = exact_json(combo)
    if exact != payload["combo"]:
        payload["combo_exact"] = exact
    if config_hash is not None:
        payload["config_hash"] = config_hash
    if code_hash is not None:
        payload["code_hash"] = code_hash
    if _records_job_fields(job_num, choices):
        payload["job_num"] = job_num
        payload["choices"] = choices
    if budget_id is not None:
        payload["budget_id"] = budget_id
    if run_id is not None:
        payload["run_id"] = run_id
    if job_id is not None:
        payload["job_id"] = job_id
    if metrics is not None:
        payload["metrics"] = metrics
    if no_metrics:
        payload["no_metrics"] = True
    if _is_job_entry(submitit):
        payload["submitit"] = dict(submitit)
    if restart:
        payload["restart"] = int(restart)
    if is_resume is not None:
        payload["is_resume"] = bool(is_resume)
    if last_ckpt is not None:
        payload["last_ckpt"] = last_ckpt
    if reused in ("resume", "cache"):
        payload["reused"] = reused
    if isinstance(overrides, list) and all(isinstance(t, str) for t in overrides):
        payload["overrides"] = list(overrides)
    # A record that replaces another cell's marks the checkpoints that cell
    # left in the dir; this cell is never handed one of them, and its later
    # records carry the mark (#355). So does one of this cell under another
    # config, task code (#391) or project code.
    ours = (run_id, config_hash, code_hash, code_deps)
    prior = read_cell_status(cell_dir)
    mark = _foreign_mark(Path(cell_dir), combo, *ours, status=status, prior=prior)
    if mark is not None:
        payload["foreign_ckpts"] = mark
    if status != "completed" and _hands_on(prior, combo, *ours, status=status):
        code_deps = joined_project_records(prior.get("code_deps"), code_deps)
    if code_deps is not None:
        payload["code_deps"] = code_deps
    _atomic_write_json(Path(cell_dir) / STATUS_FILE, payload)


# The fields a record's ``submitit`` entry may hold; ``job_id`` and ``logs``
# are always there (#345).
_JOB_ENTRY_KEYS = frozenset({"job_id", "logs", "host", "partition"})


def _is_job_entry(entry: Any) -> bool:
    """Whether ``entry`` is a record's ``submitit`` entry as written."""
    return (
        isinstance(entry, dict)
        and {"job_id", "logs"} <= set(entry) <= _JOB_ENTRY_KEYS
        and all(isinstance(v, str) and v for v in entry.values())
    )


#: The format of the records `write_cell_status` writes, in each one's
#: ``format``. 1: one writer per cell attempt. Only global rank 0 of a job
#: of several tasks writes the record and the metrics file, and a cell's
#: first write removes a metrics file another run left, so a metrics file
#: beside a record of this format that says its task returned None is never
#: that attempt's. A record with no format (0.20.0, 0.21.0, or one written
#: by hand) may be a sibling task's, written over the first task's record
#: beside the metrics file that task wrote, the cell's result (#374).
RECORD_FORMAT = 1


def record_format(record: Any) -> int | None:
    """A record's ``format`` (`RECORD_FORMAT`), or None when it has none, or
    one of another type than mushin writes (an int, not a bool): such a
    field reads as absent."""
    value = record.get("format") if isinstance(record, dict) else None
    return value if type(value) is int else None


def wrote_no_metrics(record: Any) -> bool:
    """Whether a cell's record says its attempt completed with no metrics:
    its task returned None, so it wrote no metrics file (#364)."""
    return (
        isinstance(record, dict)
        and record.get("status") == "completed"
        and record.get("no_metrics") is True
    )


# `_foreign_mark`'s and `discover_last_ckpt`'s default: read the record in
# the dir now, rather than one the caller read.
_UNREAD = object()


def _hands_on(
    prior: Any,
    combo: Any,
    run_id: str | None,
    config_hash: Any,
    code_hash: Any,
    code_deps: Any,
    *,
    status: str | None = None,
) -> bool:
    """Whether the checkpoints beside ``prior``, the record in a cell's dir,
    go on under the record of ``combo`` about to replace it: ``prior`` is a
    record of the same cell, of this run, or of the same config and code
    (`_same_fingerprint`), or one a skipped record stands in for
    (`_foreign_mark` says why each)."""
    if not isinstance(prior, dict) or not isinstance(prior.get("combo"), dict):
        return False
    if not same_cell(prior["combo"], combo):
        return False
    ours = run_id is not None and prior.get("run_id") == run_id
    kept = status == "skipped" and (config_hash, code_hash) == (
        prior.get("config_hash"),
        prior.get("code_hash"),
    )
    return ours or kept or _same_fingerprint(prior, config_hash, code_hash, code_deps)


def _foreign_mark(
    cell_dir: Path,
    combo: Any,
    run_id: str | None = None,
    config_hash: str | None = None,
    code_hash: str | None = None,
    code_deps: dict | None = None,
    status: str | None = None,
    prior: Any = _UNREAD,
) -> dict | None:
    """For the record of ``combo`` about to be written in ``cell_dir``: the
    mark of a record of this cell, carried; when it replaces another cell's
    record (or one that cannot be read, failing closed), or a record of this
    cell under another config, task code or project code, or one it cannot be
    shown to share them with (`_same_fingerprint`), the checkpoints there
    (`_checkpoints_mark`); None over no record.

    A record of this run (``run_id``) is this cell's whatever its
    fingerprint: a requeued attempt, or another task of the job, composes its
    config anew, and a resolver that reads a clock or a rank can give it
    another hash (#391). So is a ``"skipped"`` record that keeps the prior's
    fingerprint (`workflows._kept_fingerprint`: ``sample=`` left the cell
    out, or the budget ran out): it runs no attempt, so it hands no
    checkpoint to one, and passes the prior's on as they were, for the next
    attempt to be judged against that fingerprint as if it replaced the
    prior itself.

    ``prior`` is the record there, when the caller has read it already
    (`resume_context_and_mark`): the mark is then decided over the record its
    context was."""
    if prior is _UNREAD:
        prior = read_cell_status(cell_dir)
    if prior is None:
        if not (cell_dir / STATUS_FILE).exists():
            return None
        return _checkpoints_mark(cell_dir)
    ours = (run_id, config_hash, code_hash, code_deps)
    if _hands_on(prior, combo, *ours, status=status):
        carried = prior.get("foreign_ckpts")
        return carried if _is_mark(carried) else None
    return _checkpoints_mark(cell_dir)


def lacked_fingerprints(prior: dict, code_hash: Any) -> list[str]:
    """The fingerprints the run that wrote ``prior``, a cell's record, had
    none of, where a run with ``code_hash`` (None for a task with no source)
    has one: ``"config"`` and ``"task code"``. A record of a format
    (`RECORD_FORMAT`, mushin 0.22.0 and later) holds every fingerprint its
    run had, so one it lacks, that run had none of: a config holding a
    value mushin cannot compare (an object a resolver returns), or one that
    did not resolve; a task whose source could not be read. A record with no
    format may be from before mushin took fingerprints, and is judged as
    such (`_same_fingerprint`, `workflows._TaskRunner._settle`).

    Such a record's result and checkpoints cannot be shown to be of any
    config or task code: they were reused unchecked, and its checkpoints
    handed on, under whatever config the next run had. A task with no source
    in either run is not named: a resume does not see an edit to such a
    task, which `run()` warns of, and its completed cells are reused."""
    if not isinstance(prior.get("format"), int):
        return []
    lacked = []
    if prior.get("config_hash") is None:
        lacked.append("config")
    if prior.get("code_hash") is None and code_hash is not None:
        lacked.append("task code")
    return lacked


def _same_fingerprint(
    prior: dict, config_hash: Any, code_hash: Any, code_deps: Any = None
) -> bool:
    """Whether a record of a cell from another run can be shown to have the
    config, the task code and the project code the task reaches of the record
    about to replace it, so that the checkpoints it left are the new record's
    to resume from (#391). The rule is resume reuse's for a completed result
    (`workflows._TaskRunner._reuse_prior`), so a cell is resumed from its
    checkpoint where its result would have been reused.

    The project code (``code_deps``) was left out of it up to mushin 0.23.1:
    a cell run again because a module it imports had changed was handed the
    checkpoint the old module wrote. A task that restores a finished run's
    checkpoint trains no further (Lightning's ``ckpt_path``), so the old
    code's result was recorded as the new code's. It is judged as the reuse
    of a result judges it (`changed_project_code`): on the files both records
    have, and as unchanged where one of them has no such record. A cell that
    did not complete under 0.23.1 or earlier left none, and its checkpoint
    still goes on.

    A config with no fingerprint (one that holds a value mushin cannot
    compare, such as an object a resolver returns, or that cannot be
    resolved) matches no record, whatever the prior holds: two runs of a
    config whose resolver returns an object would otherwise share
    checkpoints however that object's settings changed between them.

    Task code the new record has no fingerprint of (its source cannot be
    read) matches no prior that has one. Under a prior that has none either,
    neither run's task has source; a resume does not see an edit to such a
    task, which `run()` warns of, and its checkpoints are handed on as its
    completed results are reused.

    A prior that lacks a hash the new record has matches it only where it
    has no format: such a record may have been written before mushin
    recorded that fingerprint, and resume reuse takes its result unchecked
    too, so a sweep begun under that mushin resumes from its checkpoints
    after an upgrade, as its completed cells are reused. A record of a
    format lacks one only where its run had none (`lacked_fingerprints`),
    and matches no record that has it: its checkpoints went to the next run
    whose config had a fingerprint, whatever that config was."""
    if config_hash is None or lacked_fingerprints(prior, code_hash):
        return False
    for was, now in (
        (prior.get("config_hash"), config_hash),
        (prior.get("code_hash"), code_hash),
    ):
        if was is not None and was != now:
            return False
    return not changed_project_code(prior.get("code_deps"), code_deps)


def _record_of_an_earlier_run(cell_dir, combo: Any, run_id: str | None) -> dict | None:
    """The record in ``cell_dir`` when it is one of ``combo`` that another
    run than ``run_id`` wrote; else None."""
    prior = read_cell_status(cell_dir)
    if not isinstance(prior, dict) or not isinstance(prior.get("combo"), dict):
        return None
    if not same_cell(prior["combo"], combo):
        return None
    if run_id is not None and prior.get("run_id") == run_id:
        return None
    return prior


def checkpoint_of_other_code(
    cell_dir,
    combo: Any,
    run_id: str | None,
    config_hash: Any,
    code_hash: Any,
    code_deps: Any,
) -> tuple[Path, list[str]] | None:
    """The checkpoint an attempt of ``combo`` about to record itself in
    ``cell_dir`` is refused only because project code the task reaches has
    changed since the run that left it, with the entries that changed
    (`changed_project_code`); None when there is no such checkpoint, or
    another reason to refuse it. The runner warns of it: an edit to a module
    the task imports, made to fix what stopped the cell, otherwise restarts a
    long training without a word."""
    prior = _record_of_an_earlier_run(cell_dir, combo, run_id)
    if prior is None or not _same_fingerprint(prior, config_hash, code_hash):
        return None
    changed = changed_project_code(prior.get("code_deps"), code_deps)
    if not changed:
        return None
    mark = prior.get("foreign_ckpts")
    found = discover_last_ckpt(cell_dir, mark=mark)
    return None if found is None else (found, changed)


def checkpoint_refused(
    cell_dir, combo: Any, run_id: str | None, config_hash: Any, code_hash: Any
) -> tuple[Path, list[str]] | None:
    """The checkpoint an attempt of ``combo`` about to record itself in
    ``cell_dir`` is refused only for a fingerprint one of the two runs
    lacks, with what is lacked: ``"config"`` and ``"task code"`` for this
    attempt's, ``"earlier config"`` and ``"earlier task code"`` for those the
    run that wrote the record there had none of (`lacked_fingerprints`).
    The record there is this cell's, from another run, and no hash both have
    differs, so the attempt's record marks that run's checkpoints foreign
    (`_same_fingerprint`) where it would hand over the one
    `discover_last_ckpt` finds now. None when neither lacks anything
    `_same_fingerprint` asks of it, or the record is this run's or another
    cell's, or of another config or task code, or there is no checkpoint to
    hand over; the runner warns of the refusal (#391)."""
    prior = _record_of_an_earlier_run(cell_dir, combo, run_id)
    if prior is None:
        return None
    lacks = []
    if config_hash is None:
        lacks.append("config")
    if code_hash is None and prior.get("code_hash") is not None:
        lacks.append("task code")
    lacks += [f"earlier {what}" for what in lacked_fingerprints(prior, code_hash)]
    if not lacks:
        return None
    for was, now in (
        (prior.get("config_hash"), config_hash),
        (prior.get("code_hash"), code_hash),
    ):
        if was is not None and now is not None and was != now:
            return None
    found = discover_last_ckpt(cell_dir)
    return None if found is None else (found, lacks)


def _checkpoints_mark(cell_dir: Path) -> dict | None:
    """The checkpoints at ``cell_dir``'s top, as a record marks them
    foreign: each entry named ``*.ckpt`` in any case, a file or a directory
    (a sharded checkpoint), by its name lowercased, and the newest mtime
    (ns) among them. One the cell writes later is newer, or has a new name
    (one ``pre_task`` stages with its source's time); None when there is
    none."""
    names, newest = [], None
    try:
        entries = list(Path(cell_dir).iterdir())
    except OSError:
        return None
    for entry in entries:
        if not entry.name.lower().endswith(".ckpt"):
            continue
        try:
            mtime = entry.stat().st_mtime_ns
        except OSError:
            continue
        names.append(entry.name.lower())
        newest = mtime if newest is None else max(newest, mtime)
    if newest is None:
        return None
    return {"names": sorted(names), "until_ns": newest}


def _is_mark(mark: Any) -> bool:
    return (
        isinstance(mark, dict)
        and isinstance(mark.get("names"), list)
        and isinstance(mark.get("until_ns"), int)
    )


def _records_job_fields(num: Any, choices: Any) -> bool:
    """The one rule for what the sidecar records and what a reload accepts:
    a job number and choices as Hydra writes them, the choices a mapping (a
    number is never recorded without them)."""
    from ._hydra_yaml import job_fields_as_written

    return isinstance(choices, dict) and job_fields_as_written(num, choices)


def sidecar_state(
    cell_dir, hydra_yaml=None, *, latest_run: str | None = None
) -> tuple[tuple[int, dict] | None, bool]:
    """The job number and config-group choices this cell's status sidecar
    records, as ``read_hydra_job`` reads them from its hydra.yaml, and
    whether the sidecar gives way to ``hydra_yaml``.

    The first is None when the sidecar has none to use: a sweep from before
    they were recorded, a field of the wrong shape (choices must be a
    mapping; a sidecar never records a number without them), a sidecar that
    gives way, or a ``hydra_yaml`` that is there but cannot be examined.

    The sidecar gives way when it is older. Hydra writes a job's hydra.yaml
    before the task runs, and the task writes the sidecar, so one older than
    the hydra.yaml beside it predates that job: a previous sweep's record of
    a reused directory (the new job was killed before its first status
    write), or a copy that did not keep the files' times.
    `record_of_another_run` then judges it by the run that snapshot names.
    With ``latest_run`` (the run the sweep's multirun.yaml names), it also
    gives way when it does not stand beside ``hydra_yaml`` (`judge_record`:
    a late record of another run, newer than the latest run's snapshot). A
    record that does not stand is not the dir's cell's, so it keys nothing:
    the job number and config-group choices are the snapshot's, as every
    view takes them."""
    if hydra_yaml is not None:
        # The sidecar's age is taken before its content: a sidecar replaced in
        # between is then read in its newer state, and only its age is
        # understated, so the comparison errs toward hydra.yaml.
        try:
            written = (Path(cell_dir) / STATUS_FILE).stat().st_mtime_ns
        except OSError:
            return None, False
        try:
            newer = Path(hydra_yaml).stat().st_mtime_ns > written
        except FileNotFoundError:  # no hydra.yaml: nothing newer to defer to
            newer = False
        except OSError:  # unreadable: let the hydra.yaml path report it
            return None, False
        if newer:
            return None, True
    status = read_cell_status(cell_dir)
    if status is None:
        return None, False
    if (
        latest_run is not None
        and hydra_yaml is not None
        and status.get("run_id") != latest_run
    ):
        # Only a record of another run than the latest can fail to stand
        # (`judge_record`), so the latest run's records are not judged again.
        from ._sweep_io import judge_record

        judged = judge_record(cell_dir, Path(hydra_yaml), status, latest_run=latest_run)
        if not judged.stands:
            return None, True
    num = status.get("job_num")
    choices = status.get("choices")
    return ((num, choices) if _records_job_fields(num, choices) else None), False


def record_of_another_run(record: dict | None, stamp: Any) -> bool:
    """Whether a cell's status ``record`` was written by another run than
    the one whose job wrote the hydra.yaml beside it (``stamp``, its
    ``hydra.job.mushin_run_id``), asked of a record found older than that
    hydra.yaml (`sidecar_state`): the job died after Hydra's snapshot and
    before its first record, so the record is an earlier run's, of this cell
    or, in a reused directory, another (#355). A record from before
    ``run_id`` was recorded is an earlier version's, so another run's. A
    snapshot without the stamp (a sweep from before it) says nothing, and
    the record stands, as does one a copy without its files' times left
    older than its hydra.yaml: both carry the same run. A record this run
    wrote since (the job finished after all) names that run, and stands."""
    if record is None or not isinstance(stamp, str):
        return False
    return record.get("run_id") != stamp


def record_predates(cell_dir, hydra_yaml) -> bool:
    """Whether the cell's status record is older than ``hydra_yaml``, the
    test `sidecar_state` makes, by the files' ages alone; False when either
    cannot be stat'ed. Take it before reading the record, as `sidecar_state`
    does: a record replaced in between is then read in its newer state."""
    try:
        written = (Path(cell_dir) / STATUS_FILE).stat().st_mtime_ns
        return Path(hydra_yaml).stat().st_mtime_ns > written
    except OSError:
        return False


#: The line `OmegaConf.to_yaml` writes for ``hydra.job.mushin_run_id``, inside
#: the ``  job:`` section of ``hydra:``: a key indented by four spaces.
_STAMP_KEY = "    mushin_run_id: "
#: An unquoted YAML scalar that would load as a number, a boolean or null.
_NOT_A_STRING = re.compile(
    r"[-+]?(\d[\d_]*(\.\d*)?([eE][-+]?\d+)?|\.\d+([eE][-+]?\d+)?|\.inf|\.nan)"
    r"|null|~|true|false|yes|no|on|off",
    re.IGNORECASE,
)


def snapshot_run_stamp(hydra_yaml) -> str | None:
    """The run a job's hydra.yaml names (``hydra.job.mushin_run_id``),
    read from its own line in the ``job:`` section, with no YAML parser:
    ``run()`` writes a plain id, which the emitter quotes when it would read
    as anything but a string. On every hydra.yaml Hydra or mushin writes it
    gives what `_hydra_yaml.hydra_run_stamp` gives for the parsed file
    (a value written by hand, such as an escaped string, may read
    differently): None for a file that cannot be read or names no run, or a
    value that is not a plain id (empty, ``???``, an interpolation, or a
    number)."""
    try:
        text = Path(hydra_yaml).read_text(encoding="utf-8")
    except (OSError, ValueError):
        return None
    in_job, value = False, None
    for line in text.splitlines():
        if line.strip() and len(line) - len(line.lstrip(" ")) <= 2:
            in_job = line.rstrip() == "  job:"  # a section of ``hydra:``
        elif in_job and line.startswith(_STAMP_KEY):
            value = line[len(_STAMP_KEY) :].strip()
            break
    if value is None:
        return None
    if len(value) >= 2 and value[0] == value[-1] and value[0] in "'\"":
        value = value[1:-1]
    elif _NOT_A_STRING.fullmatch(value):
        return None
    if not value or value == "???" or "${" in value:
        return None
    return value


class Unresolved:
    """What ``resolved_config`` returns for a config that cannot be
    resolved, with the ``error`` resolving it raised: a resume names it when
    it declines to reuse a cell it cannot check (`_TaskRunner._settle`)."""

    __slots__ = ("error",)

    def __init__(self, error: BaseException) -> None:
        self.error = error


def resolved_config(cfg):
    """A job config as plain containers with its interpolations resolved, or
    an `Unresolved` when it cannot be. A cell resolves its config once, here,
    and its fingerprint and its ``_target_`` scan share the result: resolving
    a large structured config is not free, and a resolver that reads a clock
    or a counter then gives both the same values. A config that is already
    plain containers (or an `Unresolved`) is returned as it is.

    Any error is caught, since a resolver is the user's code and can raise
    anything: the config then has no fingerprint, so a resume does not reuse
    a cell whose prior result has one, and the job's own resolution (its
    task wrapper's) raises the error where the cell runs."""
    try:
        from omegaconf import OmegaConf

        return (
            OmegaConf.to_container(cfg, resolve=True)
            if OmegaConf.is_config(cfg)
            else cfg
        )
    except Exception as error:  # noqa: BLE001 - a resolver's error; the cell's own resolution raises it
        return Unresolved(error)


def config_fingerprint(cfg) -> str | None:
    """Stable short hash of the fully-resolved job config, or None if the
    config cannot be resolved/serialized.

    Guards resume reuse: a completed cell's cached metrics are only returned
    when the config that would run now matches the one that produced them;
    otherwise a changed NON-swept value (same combo key) would silently mix
    results from two configurations into one dataset. Task *source* changes are
    guarded separately by ``code_fingerprint``."""
    return resolved_config_hash(resolved_config(cfg))


def resolved_config_hash(data) -> str | None:
    """``config_fingerprint`` of a config ``resolved_config`` returned, or
    None for an `Unresolved` one, or one holding a value that cannot be
    written faithfully (`resolved_config_error`)."""
    if isinstance(data, Unresolved):
        return None
    try:
        payload = _config_payload(data)
    except Exception:  # noqa: BLE001 - no fingerprint; resolved_config_error says why
        return None
    return _short_hash(payload.encode())


def resolved_config_error(data) -> BaseException | None:
    """What writing a resolved config for its fingerprint raises (a value
    with no faithful text, a structure nested too deep), or None; asked only
    of one with no fingerprint, to name the reason."""
    if isinstance(data, Unresolved):
        return data.error
    try:
        _config_payload(data)
    except _Unrepresented as why:
        return TypeError(f"it holds {why}, which mushin cannot compare")
    except Exception as error:  # noqa: BLE001 - the error is what is asked for
        return error
    return None


def _config_payload(data) -> str:
    """The text a resolved config's fingerprint hashes. A config of JSON's
    own types (dicts keyed by strings, lists, strings, numbers, booleans,
    None), which an ordinary config resolves to, is its JSON text with
    sorted keys: the text mushin always hashed, so the sweeps it recorded
    resume and its ``cache_dir`` entries still hit. JSON's literals keep
    those types apart (``1``, ``1.0``, ``true`` and ``"1"`` differ).

    Any other config is written with each container and each value of a
    type JSON lacks named by its type (`_typed_config`). JSON writes a key
    only as its text, and mushin 0.22.1 and earlier wrote any other value as
    its ``str``, so ``{0: x}`` and ``{"0": x}``, or a path and its text,
    shared a fingerprint, and a dict keyed by an enum, by bytes or by keys
    of mixed types left the whole config with none, which a resume then
    reused unchecked. The typed text opens with a line, and JSON written
    without an indent holds no line break, so it never equals the first
    kind's."""
    if _json_plain(data):
        return json.dumps(data, sort_keys=True)
    return "typed\n" + json.dumps(_typed_config(data))


def _json_plain(value: Any) -> bool:
    """Whether ``value`` is of JSON's own types throughout: a dict keyed by
    strings, a list, a string, a number, a boolean or None (exactly those
    types: an ``IntEnum`` member or a ``str`` subclass is not)."""
    kind = type(value)
    if kind is dict:
        return all(type(k) is str and _json_plain(v) for k, v in value.items())
    if kind is list:
        return all(_json_plain(v) for v in value)
    return value is None or kind in (str, int, float, bool)


def _typed_config(value: Any) -> Any:
    """A resolved config as JSON in which each container names its kind and
    each value of a type JSON lacks its type: a dict as ``["dict", [[key,
    value], ...]]``, its items in the order of their keys' texts, a list or
    a tuple as ``["list", [...]]`` or ``["tuple", [...]]``, and any other
    value (bytes, a path, an enum member, a value a resolver returns) as
    ``["value", text]`` with its `_value_text`, which raises
    `_Unrepresented` for one it cannot write faithfully. Strings, numbers,
    booleans and None stay JSON's own. Every array is one of these tagged
    pairs, so the text reads back to one value only."""
    kind = type(value)
    if value is None or kind in (str, int, float, bool):
        return value
    if kind is dict:
        items = [[_typed_config(k), _typed_config(v)] for k, v in value.items()]
        items.sort(key=lambda item: json.dumps(item[0]))
        return ["dict", items]
    if kind in (list, tuple):
        return [kind.__name__, [_typed_config(v) for v in value]]
    return ["value", _value_text(value)]


def config_hash_from_before_types(prior_hash: Any, data) -> bool:
    """Whether ``prior_hash``, a record's ``config_hash`` (None when it has
    none), is what mushin 0.22.1 and earlier recorded for the resolved config
    ``data``, which its typed fingerprint (`_config_payload`) now tells from
    others: that config's JSON text with its keys, and any value of a type
    JSON lacks, written as their text, or no fingerprint where that raised
    (an enum or bytes key, keys of mixed types). That record's fingerprint
    does not tell this config from another written alike, so its result
    cannot be checked against it. False for a config of JSON's own types,
    whose fingerprint is the same as then."""
    if isinstance(data, Unresolved) or _json_plain(data):
        return False
    try:
        payload = json.dumps(data, sort_keys=True, default=str)
    except Exception:  # noqa: BLE001 - that mushin's case of no fingerprint
        return prior_hash is None
    return prior_hash == _short_hash(payload.encode())


def code_fingerprint(
    fn, *, resume: bool = False, caching: bool = False, role: str = "task"
) -> str | None:
    """Stable short hash of a task's code (`code_identity`), or None if no
    source of it can be read. Of a ``pre_task``'s too (``role``), which the
    project-code record then holds (`PRE_TASK_CODE`).

    Complements ``config_fingerprint`` in the resume guard: a task whose
    *body* was edited between runs (same config, same combo key) would
    otherwise have its stale cached metrics silently returned. Only the task
    function's own source, the values it closes over, the defaults of its
    parameters not written as literals in that source, and the arguments a
    ``functools.partial`` binds to it, are hashed; the project code it
    reaches (helpers, module-level constants) is covered by
    ``project_fingerprints``, installed packages and data files by neither,
    so a fresh ``working_dir`` is still the safe choice after upgrading a
    dependency or changing the data. What the hash could not cover (a bound
    value it cannot represent, a source file changed since it was imported)
    leaves the task out of ``cache_dir`` (`partial_task_cacheable`), and a
    resume does not see a change there. A task with no source at all
    (defined in a script piped to ``python -``, by ``python -c`` or
    ``exec``) has no hash: a resume compares no task code
    (`_TaskRunner._reuse_prior`), and it keys no ``cache_dir`` entry. Either
    is warned about here on a run that resumes (``resume``) or uses
    ``cache_dir`` (``caching``), saying what that run does about it
    (`_unfingerprinted`): the fingerprint matters to nothing else, so a
    plain run records it and says nothing.

    A plain function's hash is its source's, as it always was (one whose
    defaults are all literals too), so a sweep recorded before partials were
    covered resumes without re-running; a partial's covers its arguments
    too, so such a sweep re-runs once, as does one of a function that closes
    over values or has a default its source does not fix (``factor=scale``),
    recorded by mushin 0.22.1 or earlier."""
    identity, uncovered = code_identity(fn)
    if (resume or caching) and (uncovered or identity is None):
        warn_best_effort(
            _unfingerprinted(
                fn, identity, uncovered, resume=resume, caching=caching, role=role
            ),
            stacklevel=3,
        )
    if identity is None or _SOURCE_DIGEST.fullmatch(identity):
        return identity
    return _short_hash(identity.encode())


def _unfingerprinted(
    fn,
    identity: str | None,
    uncovered: list[str],
    *,
    resume: bool,
    caching: bool,
    role: str = "task",
) -> str:
    """The warning `code_fingerprint` gives for a task (or ``pre_task``:
    ``role``) whose fingerprint leaves something out (``uncovered``) or that has
    none (``identity`` None), saying what a resume and ``cache_dir`` each do
    about it."""
    if identity is not None:
        # Written `?` in the identity: the fingerprint is the same whatever
        # it holds, so a record matches it whatever it held then.
        lacks = f"the {role}'s fingerprint does not cover {'; '.join(uncovered)}"
        resumed = (
            "A resume does not compare it: it reuses each cell completed "
            "before, whatever it was when the cell ran; use a fresh "
            "working_dir after changing it."
        )
    else:
        name = getattr(fn, "__qualname__", None) or type(fn).__qualname__
        why = "; ".join(uncovered) or (
            f"no source of the {role} {name} can be read (no file holds it: a "
            "script piped to python, python -c, exec)"
        )
        lacks = f"the {role}'s code has no fingerprint: {why}"
        resumed = (
            "A resume does not see an edit to it: it reuses each cell recorded "
            f"with no fingerprint of the {role}'s code, and runs again each one "
            "recorded with one"
            # A record compares what a pre_task's says; a task's says nothing.
            + (
                "; a cell it runs does not resume from a checkpoint an earlier "
                "run left."
                if role == "task"
                else "."
            )
        )
    said = [f"resume/cache_dir: {lacks}."]
    if resume:
        said.append(resumed)
    if caching:
        said.append(
            f"The {'task is' if role == 'task' else 'sweep is'} kept out of "
            "cache_dir: its cells are neither looked up there nor stored there."
        )
    if identity is None and not uncovered:
        said.append(f"Define the {role} in a file to have its edits seen.")
    return " ".join(said)


#: A function's identity when it is its source's hash alone (`code_identity`).
_SOURCE_DIGEST = re.compile(r"[0-9a-f]{16}")


class _Unrepresented(Exception):
    """A bound value `_value_text` cannot give a faithful text of."""


#: How deep `code_identity` unwraps partials, decorators and the values they
#: bind: far past any real task, short of a RecursionError.
_VALUE_DEPTH = 64


def code_identity(fn) -> tuple[str | None, list[str]]:
    """The identity of a task's code, which the resume guard compares
    (`code_fingerprint`), and what it could not cover, as phrases for a
    warning.

    A function with source is its source's hash. What the source does not
    fix follows it, as it is when the identity is taken: the defaults of
    its parameters, ``:defaults[<name>=<value>,...]``, but for one written
    in the source as a literal (``lr=0.1``, ``name="x"``, ``(1, 2)``, which
    `ast.literal_eval` reads) that it still equals (`_unfixed_defaults`),
    and the values it closes over, ``:closure[<name>=<value>,...]``, so two
    functions a factory makes over other values (``def transform(x,
    factor=scale)``, or a body that reads ``scale``) differ; a function with
    neither is its source's hash alone, as mushin always wrote it. A module
    among them is written by its name (its code is the project record's),
    any other value as a bound value below. Decorators
    (``functools.wraps``) and ``functools.partial`` are unwrapped in any
    order and depth: a partial is ``partial:<its function's>:<args>:
    <sorted keywords>``, so two partials of one function over other
    arguments differ, and a callable object, which has no source of its
    own, ``obj:<its class's>:<its sorted attributes>``; a method of an object
    that has attributes is ``bound:<its function's>:<those>``. Bound values are
    written as their ``repr`` when that is faithful (plain scalars, strings
    and containers of them), else as `_value_text`; one
    neither can represent (an object of an arbitrary class) is written
    ``?`` and named in what is not covered. A function or partial found in
    a bound value, at any depth (one closed over or taken as a default, one
    held in a list closed over, one bound by a partial), is written by its
    own identity, through this walk; one that refers back to a function or
    partial being written is written ``<cycle>``, and one with no source
    ``?``, named in what is not covered. Each part is delimited (a group in
    brackets, a value self-delimiting by `_value_text`), so two functions
    are written alike only where their sources and values are. None when no
    source of the code can be read: there is none (a builtin, a function
    defined at the prompt), or what is read is not the code that runs (its
    file changed since it was imported, and tokenizing the lines found
    there failed), which is named in what is not covered."""
    import inspect
    import tokenize
    import types

    uncovered: list[str] = []

    def bound(value: Any, what: str, depth: int) -> str:
        if _plain(value):
            return repr(value)
        try:
            return _value_text(value, code=lambda code: code_text(code, what, depth))
        except _Unrepresented as why:
            uncovered.append(f"{what} ({why})")
            return "?"

    def code_text(code: Any, what: str, depth: int) -> str:
        # A function or partial in a bound value: its own identity, through
        # this walk, so one that refers back to what is being written ends
        # there, and what its closure holds is named as the task's is.
        said = len(uncovered)
        inner = identity(code, depth + 1)
        if inner is None:
            if len(uncovered) == said:
                uncovered.append(f"{what} ({_code_name(code)}, code with no source)")
            return "?"
        return _code_text(code, inner)

    def held(value: Any, what: str, depth: int) -> str:
        # A value a function holds (closed over, or a parameter's default).
        if isinstance(value, types.ModuleType):
            return f"module:{_name_text(value.__name__)}"  # the project record's
        # As a partial's bound value: a list or dict by its items, as they
        # are when the run starts (one the task appends to then differs at
        # the next run in the same process, which runs its cells again).
        return bound(value, what, depth)

    def closed_over(fn: Any, depth: int) -> str:
        return ",".join(
            f"{name}={cell_text(cell, name, fn, depth)}"
            for name, cell in zip(fn.__code__.co_freevars, fn.__closure__, strict=True)
        )

    def cell_text(cell: Any, name: str, fn: Any, depth: int) -> str:
        what = f"the value {name!r} that {fn.__qualname__} closes over"
        try:
            value = cell.cell_contents
        except ValueError:  # a name its enclosing function never bound
            return "<unbound>"
        return held(value, what, depth)

    def defaulted(fn: Any, depth: int) -> str:
        return ",".join(
            f"{name}="
            + held(value, f"the default of {name!r} in {fn.__qualname__}", depth)
            for name, value in _unfixed_defaults(fn)
        )

    # The functions and partials being written: one that a value they hold
    # refers back to (a local function that calls itself, a list closed
    # over that holds the task, a partial bound to a list holding it) is
    # written as a reference, not followed again.
    active: set[int] = set()

    def identity(target: Any, depth: int) -> str | None:
        if depth > _VALUE_DEPTH:
            uncovered.append("its wrappers, nested too deep")
            return None
        if id(target) in active:
            return "<cycle>"
        active.add(id(target))
        try:
            return written(target, depth)
        finally:
            active.discard(id(target))

    def written(target: Any, depth: int) -> str | None:
        if isinstance(target, functools.partial):
            inner = identity(target.func, depth + 1)
            if inner is None:
                return None
            what = "the arguments a functools.partial binds"
            args = bound(target.args, what, depth)
            kw = bound(sorted((target.keywords or {}).items()), what, depth)
            return f"partial:{inner}:{args}:{kw}"
        if type(target) is types.MethodType:
            # `Exp(lr=0.1).train`: the object's state is the task's as much as a
            # partial's arguments are, and no file holds it. A class method's
            # class is in one, and a method of an object without any attribute
            # is its function's source, as mushin always wrote it.
            inner = identity(target.__func__, depth + 1)
            owner = target.__self__
            if inner is None or isinstance(owner, type):
                return inner
            said = state_of(owner, depth)
            return inner if said == "[]" else f"bound:{inner}:{said}"
        if callable(target):
            try:
                unwrapped = inspect.unwrap(target)
            except ValueError:  # a __wrapped__ cycle: identify what we have
                unwrapped = target
            if unwrapped is not target:
                return identity(unwrapped, depth + 1)
        try:
            source = _short_hash(inspect.getsource(target).encode())
        except (OSError, TypeError):
            pass  # no source of its own: a callable object, or none at all
        except (tokenize.TokenError, SyntaxError) as error:
            name = getattr(target, "__qualname__", None) or type(target).__qualname__
            uncovered.append(
                f"the code of {name} ({_error_kind(error)}: its file changed "
                "since it was imported, so its source cannot be read)"
            )
            return None
        else:
            # A function a factory makes (`make_task(scale)`) has one source
            # for every value it closes over, or that a default of its
            # parameters takes (`def transform(x, factor=scale)`), and
            # neither the config nor the project-code record holds that
            # value.
            if not inspect.isfunction(target):
                return source
            # Lambdas that share a line share its source too
            # (`first, second = lambda x: x + 1, lambda x: x + 1000`): each
            # counts by its own text there as well.
            told, text = _lambda_text(target)
            if not told:
                uncovered.append(
                    f"the code of {_code_name(target)} (one of several lambdas "
                    f"on line {target.__code__.co_firstlineno} of its file "
                    "that its code does not tell apart: Python records no "
                    "columns, under -X no_debug_ranges, or its file changed "
                    "since it was imported)"
                )
                return None
            if text is not None:
                source += f":lambda[{_short_hash(text.encode())}]"
            defaults = defaulted(target, depth)
            if defaults:
                source += f":defaults[{defaults}]"
            if target.__closure__:
                source += f":closure[{closed_over(target, depth)}]"
            return source
        if inspect.isroutine(target) or isinstance(target, type):
            return None
        if not callable(target):
            return None
        cls = identity(type(target), depth + 1)
        if cls is None:
            return None
        return f"obj:{cls}:{state_of(target, depth)}"

    def state_of(target: Any, depth: int) -> str:
        what = f"the state of {type(target).__qualname__}"
        try:
            state = sorted(vars(target).items())
        except TypeError:  # no __dict__ (slots): its state is not visible
            uncovered.append(f"{what} (an object without a __dict__)")
            return "?"
        return bound(state, what, depth)

    return identity(fn, 0), uncovered


def _unfixed_defaults(fn) -> list[tuple[str, Any]]:
    """The defaults of function ``fn``'s parameters that its source does not
    fix, by name, in the order of its parameters: each but one written in
    its source as a literal (`ast.literal_eval` reads it: ``lr=0.1``,
    ``name="x"``, ``(1, 2)``, ``-1``, ``None``) that the default still is
    (of its type and ``repr``: a list one the function appends to is not).
    Every default where its definition cannot be found in its source, or
    not that one alone (two lambdas on one line that its code does not tell
    apart): which is which is then unknown (`_literal_defaults`)."""
    code = fn.__code__
    positional = code.co_varnames[: code.co_argcount]
    kwonly = code.co_varnames[
        code.co_argcount : code.co_argcount + code.co_kwonlyargcount
    ]
    given: list[tuple[str, Any]] = []
    values = fn.__defaults__
    if type(values) is tuple:
        # Aligned with the last positional parameters, as a call takes them:
        # a value past their number is never used.
        count = min(len(values), len(positional))
        given += zip(
            positional[len(positional) - count :],
            values[len(values) - count :],
            strict=True,
        )
    keyword = fn.__kwdefaults__
    if type(keyword) is dict:
        given += [(name, keyword[name]) for name in kwonly if name in keyword]
    if not given:
        return []
    literals = _literal_defaults(fn)
    return [
        (name, value)
        for name, value in given
        if literals is None
        or name not in literals
        or type(literals[name]) is not type(value)
        or repr(literals[name]) != repr(value)
    ]


def _literal_defaults(fn) -> dict[str, Any] | None:
    """The defaults of function ``fn``'s parameters that its definition
    writes as literals, by name, with the value each literal reads as; None
    when its definition cannot be found in its source file (as
    `inspect.getsource` reads it), or not alone: by its name, the line it
    starts on (its first decorator's, or its ``lambda``'s) and its
    parameters' names, as the code object holds them, and for lambdas
    that share all three, by the columns of its code (`_the_definition`)."""
    import ast

    found = _definitions(fn)
    node = None if found is None else _the_definition(fn, found[0])
    if node is None:
        return None
    args = node.args
    positional = args.posonlyargs + args.args
    written = list(
        zip(
            positional[len(positional) - len(args.defaults) :],
            args.defaults,
            strict=True,
        )
    )
    written += [
        (arg, default)
        for arg, default in zip(args.kwonlyargs, args.kw_defaults, strict=True)
        if default is not None
    ]
    literals = {}
    for arg, default in written:
        try:
            literals[arg.arg] = ast.literal_eval(default)
        except (ValueError, TypeError, RecursionError, MemoryError):
            continue  # a name, a call, an attribute: not fixed by the source
    return literals


def _definitions(fn) -> tuple[list[Any], str] | None:
    """The AST nodes of function ``fn``'s source file that could be the
    definition that compiled to its code (`_defines`), with the file's text;
    None where its source file cannot be read (as `inspect.getsource` reads
    it) or does not parse."""
    import ast
    import inspect

    try:
        lines, _ = inspect.findsource(fn)
    except (OSError, TypeError, IndexError):
        return None
    text = "".join(lines)
    tree = _parsed_source(text)
    if tree is None:
        return None
    return [node for node in ast.walk(tree) if _defines(node, fn.__code__)], text


def _the_definition(fn, found: list[Any]) -> Any:
    """The one of ``found`` (`_definitions`) that compiled to function
    ``fn``'s code, or None where that is not known.

    Lambdas that share a line and a parameter list (`_defines` cannot tell
    them apart) are told apart by the columns Python records for each
    instruction of their code (`co_positions`): each lies in the body of the
    lambda it was compiled from, and in no other's but the bodies around
    it, so the innermost body that holds all of them is its own. A lambda
    around it cannot be taken for it: its own code makes the inner one, at
    columns before the inner one's body. Without columns (``-X
    no_debug_ranges``) they are not told apart."""
    import ast

    if len(found) == 1:
        return found[0]
    spans = [
        (line, column, end_line, end_column)
        for line, end_line, column, end_column in fn.__code__.co_positions()
        if None not in (line, end_line, column, end_column)
        # An empty span (the `RESUME` each code opens with) is no column.
        and (line, column) != (end_line, end_column)
    ]
    holding = [
        node
        for node in found
        if isinstance(node, ast.Lambda)
        and spans
        and all(
            (node.body.lineno, node.body.col_offset) <= (line, column)
            and (end_line, end_column)
            <= (node.body.end_lineno, node.body.end_col_offset)
            for line, column, end_line, end_column in spans
        )
    ]
    if not holding:
        return None
    return max(holding, key=lambda node: (node.body.lineno, node.body.col_offset))


def _lambda_text(fn) -> tuple[bool, str | None]:
    """``(told, text)`` for function ``fn``, whose source `inspect.getsource`
    reads: ``(True, None)`` where its source alone tells it from every
    other definition (any but a lambda that shares its line with another of
    its parameters' names); for such a lambda, ``(True, <its own text>)``
    where its code tells which it is (`_the_definition`), ``(False, None)``
    where it does not."""
    import ast

    if fn.__code__.co_name != "<lambda>":
        return True, None
    found = _definitions(fn)
    if found is None or len(found[0]) < 2:
        return True, None
    node = _the_definition(fn, found[0])
    if node is None:
        return False, None
    return True, ast.get_source_segment(found[1], node)


def _defines(node: Any, code: Any) -> bool:
    """Whether AST ``node`` is the definition that compiled to ``code``, as
    far as its name, its first line and its parameters' names tell."""
    import ast

    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
        if node.name != code.co_name:
            return False
        start = min([node.lineno] + [d.lineno for d in node.decorator_list])
    elif isinstance(node, ast.Lambda):
        if code.co_name != "<lambda>":
            return False
        start = node.lineno
    else:
        return False
    if start != code.co_firstlineno:
        return False
    args = node.args
    count, kwcount = code.co_argcount, code.co_kwonlyargcount
    return [a.arg for a in args.posonlyargs + args.args] == list(
        code.co_varnames[:count]
    ) and [a.arg for a in args.kwonlyargs] == list(
        code.co_varnames[count : count + kwcount]
    )


@functools.lru_cache(maxsize=8)
def _parsed_source(text: str) -> Any:
    """A source file's text parsed, or None where it does not parse (a file
    changed since it was imported); kept for the next function of the same
    file."""
    import ast

    try:
        return ast.parse(text)
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        return None


def _plain(value: Any, depth: int = 0) -> bool:
    """Whether ``repr(value)`` is a faithful text of it: None, a bool, int,
    float, string or bytes, or a list, tuple or dict of such."""
    if depth > _VALUE_DEPTH:
        return False
    kind = type(value)
    if value is None or kind in (bool, int, float, str, bytes):
        return True
    if kind in (list, tuple):
        return all(_plain(v, depth + 1) for v in value)
    if kind is dict:
        return all(
            _plain(k, depth + 1) and _plain(v, depth + 1) for k, v in value.items()
        )
    return False


def _value_text(value: Any, depth: int = 0, code: Any = None) -> str:
    """A faithful text of a bound value, the same in every process that
    holds an equal value, and never the same for two others: the type and
    value of a scalar, string, bytes or path, a container's items in order
    (a dict's and a set's sorted by their texts), a numpy array's or
    scalar's dtype, shape and a hash of its bytes, an enum member by its
    class and name, a class or builtin by its qualified name and source,
    and a function or partial by its qualified name and full identity
    (`code_identity`, its defaults and closure's values included), which
    ``code`` writes when the value is part of a walk of code
    (`code_identity` passes its own, which ends a cycle back to what it is
    writing). Raises `_Unrepresented` for anything else (an instance of an
    arbitrary class, an array of objects, a numpy array of a subclass, such
    as a masked array, whose bytes are not all it holds): its ``repr`` is
    not faithful (it is truncated for a large array, and holds a memory
    address for an object), so two other values could read alike, or one
    value differently in each process.

    Each text reads back to one value: it opens with its kind, and every
    part of it is either quoted as a Python literal (a string's ``repr``),
    bracketed, or holds none of the characters that delimit the texts of a
    container's items (`_PLAIN_PATH`, `_name_text`), so where an item ends
    is never in doubt. A path is written as its text where that is plain,
    as every ordinary POSIX path's is, and as that text's ``repr``
    otherwise; a numpy scalar and an array of shape ``()`` differ. What is
    written by its name alone (an enum member's class, a class with no
    source) is written alike for two classes of one dotted name (module
    ``a.b``'s ``C`` and module ``a``'s ``b.C``, or a class a function makes
    on each call): that name is what a worker looks it up by."""
    import enum
    import inspect
    import tokenize

    if depth > _VALUE_DEPTH:
        raise _Unrepresented("nested too deep")
    kind = type(value)
    if value is None or kind in (bool, int, float, complex, str, bytes):
        return f"{kind.__name__}:{value!r}"
    if kind in (list, tuple):
        items = ",".join(_value_text(v, depth + 1, code) for v in value)
        return f"{kind.__name__}[{items}]"
    if kind is dict:
        pairs = sorted(
            f"{_value_text(k, depth + 1, code)}:{_value_text(v, depth + 1, code)}"
            for k, v in value.items()
        )
        return "dict{" + ",".join(pairs) + "}"
    if kind in (set, frozenset):
        items = ",".join(sorted(_value_text(v, depth + 1, code) for v in value))
        return f"{kind.__name__}{{{items}}}"
    if isinstance(value, enum.Enum):
        module, qualname = str(kind.__module__), kind.__qualname__
        if (
            _PLAIN_NAME.fullmatch(module)
            and _PLAIN_NAME.fullmatch(qualname)
            and str(value.name).isidentifier()
        ):
            return f"enum:{module}.{qualname}.{value.name}"
        # A name made by `Enum("E", [("a,b", 1)])`: quoted, so it cannot
        # read as the end of the item and the start of another.
        return f"enum:{(module, qualname, str(value.name))!r}"
    if isinstance(value, PurePath):
        text = str(value)
        if not _PLAIN_PATH.fullmatch(text):
            text = repr(text)
        if kind not in _PATH_KINDS:
            # A subclass of the user's: by its qualified name, which no
            # other kind's text has.
            return f"{_name_text(f'{kind.__module__}.{kind.__qualname__}')}:{text}"
        return f"{kind.__name__}:{text}"
    numpy = sys.modules.get("numpy")
    if numpy is not None and (
        kind is numpy.ndarray
        or (isinstance(value, numpy.generic) and kind.__module__ == "numpy")
    ):
        array = numpy.asarray(value)
        if array.dtype.hasobject:
            raise _Unrepresented("a numpy array of objects")
        data = numpy.ascontiguousarray(array).tobytes()
        # A numpy scalar's shape is `()`; an array of that shape is not one
        # (`isinstance(numpy.float64(1), float)` holds), so it says so.
        shape = "array()" if kind is numpy.ndarray and not array.ndim else array.shape
        # `descr`, not `str`: a structured dtype's fields are named there.
        return f"numpy:{array.dtype.descr!r}:{shape}:{_short_hash(data)}"
    if inspect.isfunction(value) or isinstance(value, functools.partial):
        if code is not None:
            return code(value)
        # Outside a walk of code (a config's value): a walk of its own.
        identity, uncovered = code_identity(value)
        if identity is None or uncovered:
            raise _Unrepresented(
                uncovered[0]
                if uncovered
                else f"{_code_name(value)}, code with no source"
            )
        return _code_text(value, identity)
    if inspect.isclass(value) or inspect.isbuiltin(value):
        name = f"{getattr(value, '__module__', None)}.{value.__qualname__}"
        try:
            source = _short_hash(inspect.getsource(value).encode())
        except (OSError, TypeError):
            # A builtin, or a class defined where no file holds it: its
            # name, which is what a worker looks it up by.
            return f"code:{_name_text(name)}"
        except (tokenize.TokenError, SyntaxError) as error:
            # Its file changed since it was imported (see code_identity).
            raise _Unrepresented(
                f"the source of {name} ({_error_kind(error)})"
            ) from error
        return f"code:{_name_text(name)}:{source}"
    raise _Unrepresented(f"a value of type {kind.__qualname__}")


#: A qualified name `_value_text` writes as it is: one of word characters,
#: dots and the angle brackets of ``<locals>`` and ``<lambda>``, which hold
#: no character that delimits an item's text (`_name_text`).
_PLAIN_NAME = re.compile(r"[\w.<>]+")

#: A path's text `_value_text` writes as it is: one with none of the
#: characters that delimit an item's text (``,`` between items, ``:`` after
#: a kind or a dict's key, brackets and braces around a container, ``=``
#: after a name in `code_identity`), no quote or backslash (a quoted text
#: opens with a quote), and no control character. Any other is written as
#: its ``repr``.
_PLAIN_PATH = re.compile(r"[^,:=\[\]{}'\"\\\x00-\x1f\x7f]+")


#: pathlib's own path classes, which `_value_text` names by their names, as
#: it always did; a subclass of the user's is named in full.
_PATH_KINDS = frozenset(
    {PurePath, PurePosixPath, PureWindowsPath, Path, PosixPath, WindowsPath}
)


def _name_text(name: str) -> str:
    """A qualified name as `_value_text` writes it: as it is where it holds
    only the characters of one (`_PLAIN_NAME`), as every name Python gives
    a module, class or function does, else as its ``repr``, which a quote
    opens, so it cannot read as a plain name followed by more."""
    return name if _PLAIN_NAME.fullmatch(name) else repr(name)


def _code_name(code: Any) -> str:
    """A function's or a partial's function's qualified name, for a text."""
    while isinstance(code, functools.partial):
        code = code.func
    name = getattr(code, "__qualname__", None) or type(code).__qualname__
    return f"{getattr(code, '__module__', None)}.{name}"


def _code_text(code: Any, identity: str) -> str:
    """A function or partial written as a bound value, from its identity
    (`code_identity`): a partial as its identity, which names its function,
    and a function as ``code:<module.qualname>:<identity>``, which is
    ``code:<name>:<its source's hash>`` for one whose source fixes all it
    holds (no closure, no default but a literal), as mushin always wrote a
    function bound to a partial, so the sweeps it recorded resume as
    before."""
    if isinstance(code, functools.partial):
        return identity
    return f"code:{_name_text(_code_name(code))}:{identity}"


def _short_hash(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()[:16]


#: The interpreter's own directories, by their sysconfig names: the standard
#: library and the installed packages. Not the bare prefixes: a project checked
#: out under the interpreter's prefix (/usr/src/app on a Debian system Python,
#: code kept inside a conda env) is still the project's own.
_FOREIGN_PATH_KEYS = ("stdlib", "platstdlib", "purelib", "platlib")


@functools.cache
def _foreign_roots() -> tuple[Path, ...]:
    """Directories whose Python files are not the project's own: the running
    interpreter's standard library and site-packages (its own, a venv's, the
    user's). The prefixes themselves are dropped, since on Windows
    ``site.getsitepackages()`` lists ``sys.prefix`` next to its
    ``Lib\\site-packages``."""
    import site
    import sys
    import sysconfig

    paths = sysconfig.get_paths()
    roots: set[str] = {paths[k] for k in _FOREIGN_PATH_KEYS if paths.get(k)}
    try:
        roots.update(site.getsitepackages())
        roots.add(site.getusersitepackages())
    except Exception:  # noqa: BLE001 - a restricted site module; nothing to add
        pass
    prefixes = set()
    for prefix in (sys.prefix, sys.base_prefix, sys.exec_prefix, sys.base_exec_prefix):
        try:
            prefixes.add(Path(prefix).resolve())
        except OSError:
            continue
    out = []
    for r in roots:
        if not r:
            continue
        try:
            path = Path(r).resolve()
        except OSError:
            continue
        if path not in prefixes:
            out.append(path)
    return tuple(out)


@functools.cache
def _installed_roots() -> dict[str, tuple[Path, ...]]:
    """For each top-level module name an installed distribution provides
    (other than an editable one), the directories that distribution is
    installed into: code on ``PYTHONPATH`` from a cluster's ``module load``, a
    ``pip install --target`` directory. An editable install is the project
    itself (``pip install -e .``, a uv project), so its modules stay the
    project's. A distribution installed under the interpreter's own
    directories is left out: its files are foreign by path already, and
    reading the metadata of every one cost a fifth of a second in every
    process. Read once per process."""
    import importlib.metadata as md

    interpreter = _foreign_roots()
    by_name: dict[str, set[Path]] = {}
    for dist in md.distributions():
        try:
            where = Path(str(dist.locate_file(""))).resolve()
            if any(where.is_relative_to(root) for root in interpreter):
                continue
            direct = dist.read_text("direct_url.json")
            if direct and json.loads(direct).get("dir_info", {}).get("editable"):
                continue
            # A legacy develop install (setup.py develop, an .egg-link) keeps its
            # .egg-info in the project's own tree, not in a site directory:
            # editable too.
            meta = getattr(dist, "_path", None)
            if meta is not None and str(meta).endswith(".egg-info"):
                if not {"site-packages", "dist-packages"} & set(Path(str(meta)).parts):
                    continue
            tops = (dist.read_text("top_level.txt") or "").split()
            if not tops:
                tops = {
                    Path(str(f)).parts[0].removesuffix(".py")
                    for f in (dist.files or [])
                    if Path(str(f)).parts and not str(f).startswith("..")
                }
        except Exception:  # noqa: BLE001 - a broken dist-info: skip it
            continue
        for top in tops:
            by_name.setdefault(top, set()).add(where)
    return {name: tuple(paths) for name, paths in by_name.items()}


def _foreign_top(top: str, loaded_only: bool = False) -> bool:
    """True when the top-level module ``top`` is foreign as a whole, so none
    of its submodules needs a lookup: mushin; one whose file an installed
    package or the standard library holds (``torch``, loaded or not: the file
    decides, so a checkout's ``code/`` stays the project's); or one with no
    file that the standard library has by name (``sys``). Any other top-level
    name with no file (a namespace package, one not found) is not: each of
    its modules is judged by its own file. ``loaded_only`` judges only a
    loaded one, by its file alone (main's rule for ``_file_entries``), so a
    record of many files does no ``find_spec`` per name it has not seen
    loaded."""
    import sys

    if top == "mushin":
        return True
    if loaded_only:  # main's rule: a loaded module, by its file alone
        module = sys.modules.get(top)
        file = _module_attr(module, "__file__") if module is not None else None
        return isinstance(file, str) and bool(file) and _foreign_by_path(file, top)
    try:
        file = _find_file(top)
        if isinstance(file, str) and file:
            return _foreign_by_path(file, top)
    except Exception:  # noqa: BLE001 - undecided here: judged per module
        return False
    return top in sys.stdlib_module_names or top in sys.builtin_module_names


@functools.cache
def _foreign_by_path(file: str, top: str) -> bool:
    try:
        path = Path(file).resolve()
    except OSError:
        return True
    try:
        installed = _installed_roots().get(top, ())
    except Exception:  # noqa: BLE001 - unreadable metadata: by path alone
        installed = ()
    return any(path.is_relative_to(root) for root in _foreign_roots() + installed)


def _is_foreign_module(name: str, file: str | None = None) -> bool:
    """True for a module that is not the project's own: the standard library,
    mushin, a file under the interpreter's library directories, or a file
    inside the install directory of a non-editable distribution that provides
    the module's top-level name. A module with a file elsewhere is the
    project's, even when an installed distribution has the same top-level name
    (a checkout's ``src`` or ``utils``, or a project installed non-editable and
    run from its checkout). ``__main__`` is the user's program, never foreign:
    in a parallel worker ``sys.modules["__main__"]`` is the launcher's own
    module, while the task's functions keep ``__main__`` as their module.
    ``file`` overrides the file looked up in ``sys.modules`` (a function's
    ``__globals__`` knows its own). Answers by file are cached; a module not
    imported yet is decided by name each time, so a later import is seen."""
    import sys

    if name == "__main__":
        return False
    top = name.partition(".")[0]
    if top == "mushin":
        return True
    if file is None:
        module = sys.modules.get(name)
        file = _module_attr(module, "__file__") if module is not None else None
    if file is None:
        file = _find_file(name)  # not imported yet: where it would load from
    if isinstance(file, str) and file:
        # The file decides: a checkout's `code/` or `test.py` is the
        # project's, though the standard library has that name.
        return _foreign_by_path(file, top)
    if top in sys.stdlib_module_names or top in sys.builtin_module_names:
        return True
    try:
        return bool(_installed_roots().get(top, ()))
    except Exception:  # noqa: BLE001 - unreadable metadata
        return False


def partial_task_cacheable(task) -> bool:
    """Whether a task may use ``cache_dir``: any task but a partial, as on
    main, and but one whose code fingerprint leaves something out
    (`code_identity`: a value a function closes over or takes as a default,
    or an object's state, that it cannot represent, or a function with no
    source). The code
    fingerprint covers a partial's bound arguments only where it can
    represent them: over one it cannot (an object), two partials over
    different data would share an entry, and an entry is shared across
    working_dirs and runs, which the warning the run that wrote it gave does
    not reach. Its bound functions' modules are still recorded."""
    if isinstance(task, functools.partial):
        return False
    return not code_identity(task)[1]


def _resolve_imports(imports, package: str | None) -> list[str]:
    """Absolute module names for ``(name, level)`` imports (their parent
    packages are added where the names are followed, ``_file_entries``)."""
    import importlib.util

    found: list[str] = []
    for name, level in imports:
        if level:
            if not package:
                continue
            try:
                name = importlib.util.resolve_name("." * level + name, package).rstrip(
                    "."
                )
            except (ImportError, ValueError):
                continue
        if name and name not in found:
            found.append(name)
    return found


def _canonical_dump(node) -> str:
    """A syntax tree as text, leaving out the fields a source does not use, so
    the same source dumps alike on Python 3.11 to 3.15 (``ast.dump`` prints
    every field, and the fields grow across minors). Unused is ``None`` or
    ``[]`` for most added fields (3.12's ``type_params``, 3.13's
    ``default_value``), and 0 for 3.15's ``is_lazy`` on an import that is not
    ``lazy`` (PEP 810). A ``lazy import`` keeps ``is_lazy=1``, so making an
    import lazy is an edit. Leaving more out (every field at its default)
    would change the dump on every version, and with it every recorded
    digest.

    A string is written with ``ascii``, which is ``repr`` for an ASCII string.
    ``repr`` escapes what the running Python's Unicode database calls
    unprintable, and each minor ships a newer database, so a literal holding a
    character new in Unicode 17 would dump differently on 3.15 than on
    3.14.

    An f-string's parts leave out an empty string: Python 3.12.0 to 3.12.4
    end a format spec that holds a field (``f"{x:<{width}}"``) with one,
    which no other version writes (3.12.5 dropped it), so a file holding
    one dumped differently there."""
    import ast

    if isinstance(node, ast.AST):
        fields = []
        for name, value in ast.iter_fields(node):
            if isinstance(node, ast.JoinedStr) and name == "values":
                value = [
                    part
                    for part in value
                    if not (isinstance(part, ast.Constant) and part.value == "")
                ]
            if value is None or value == [] or (name == "is_lazy" and value == 0):
                continue
            fields.append(f"{name}={_canonical_dump(value)}")
        return f"{type(node).__name__}({','.join(fields)})"
    if isinstance(node, list):
        return "[" + ",".join(_canonical_dump(item) for item in node) + "]"
    if isinstance(node, str):
        return ascii(node)
    return repr(node)


def _find_in(dotted: str, entries) -> tuple[object, list]:
    """``(spec, [])`` for module ``dotted`` in the directories ``entries``,
    or ``(None, portions)``: a namespace package's directories there (none if
    it is not found). Each directory's own finder, so nothing builds a
    _NamespacePath, which would need the parent imported."""
    import importlib.machinery as m
    import sys

    portions: list[str] = []
    for entry in entries:
        if not isinstance(entry, str):
            continue
        finder = sys.path_importer_cache.get(entry)
        try:
            if finder is None:
                finder = m.FileFinder(
                    entry,
                    (m.ExtensionFileLoader, m.EXTENSION_SUFFIXES),
                    (m.SourceFileLoader, m.SOURCE_SUFFIXES),
                    (m.SourcelessFileLoader, m.BYTECODE_SUFFIXES),
                )
            spec = finder.find_spec(dotted)
        except Exception:  # noqa: BLE001 - a finder that cannot look here
            continue
        if spec is None:
            continue
        if spec.loader is not None:
            return spec, []
        portions.extend(spec.submodule_search_locations or [])
    return None, portions


def _find_file(name: str) -> str | None:
    """The file a module name denotes, without importing anything: the loaded
    module's, or the one the import system would load, walking a dotted name's
    packages (namespace packages included) by their directories."""
    return _locate(name)[0]


def _locate(name: str) -> tuple[str | None, bool]:
    """``(file, folder)``: what `_find_file` says of module ``name``, and whether
    the name was found to be a folder without an ``__init__.py`` (a namespace
    package). A name this process cannot find is neither."""
    import importlib.util
    import os
    import sys

    loaded = sys.modules.get(name)
    if loaded is not None:
        file = _module_attr(loaded, "__file__")
        if isinstance(file, str) and file:
            return file, False
        return None, _module_attr(loaded, "__path__") is not None
    parts = name.split(".")
    path = None
    spec = None
    folder = False
    for i in range(len(parts)):
        dotted = ".".join(parts[: i + 1])
        if i > 0 and path is None:
            # The parent is a plain module, not a package: `from model import
            # train` names an attribute, and searching sys.path for `train`
            # would find an unrelated top-level file.
            return None, False
        loaded = sys.modules.get(dotted)
        folder = False
        if loaded is not None:
            path = _module_attr(loaded, "__path__")
            spec = _module_attr(loaded, "__spec__")
            continue
        if i == 0:
            # Every finder, for the top level only (importing nothing): an
            # editable install may be found by a meta-path finder.
            try:
                spec = importlib.util.find_spec(dotted)
            except Exception:  # noqa: BLE001 - a finder that raises
                return None, False
            if spec is None:
                return None, False
            if spec.origin is None and spec.submodule_search_locations is not None:
                # A top-level namespace package: its directories on sys.path.
                folder = True
                path = [
                    os.path.join(e or os.curdir, dotted)
                    for e in sys.path
                    if isinstance(e, str)
                    and os.path.isdir(os.path.join(e or os.curdir, dotted))
                ]
            else:
                path = spec.submodule_search_locations
            continue
        spec, portions = _find_in(dotted, list(path))
        if spec is None:
            if not portions:
                return None, False
            path = portions  # a namespace portion
            folder = True
            continue
        path = spec.submodule_search_locations
    if spec is None or not spec.has_location or not spec.origin:
        return None, folder
    return spec.origin, False


def _is_main_guard(node) -> bool:
    """``if __name__ == "__main__":`` (either way round)."""
    import ast

    if not isinstance(node, ast.If) or not isinstance(node.test, ast.Compare):
        return False
    if len(node.test.ops) != 1 or not isinstance(node.test.ops[0], ast.Eq):
        return False
    parts = [node.test.left, *node.test.comparators]
    names = {p.id for p in parts if isinstance(p, ast.Name)}
    consts = {p.value for p in parts if isinstance(p, ast.Constant)}
    return "__name__" in names and "__main__" in consts


def _strip_tree(tree, main_guards: bool = True):
    """A module's syntax tree without what does not run on import or is not
    code: ``if __name__ == "__main__":`` blocks (an imported module's driver
    block) and docstrings, at any depth. ``main_guards=False`` keeps the
    guards: in a driver script they run, in its helpers too."""
    import ast

    def is_doc(node) -> bool:
        return (
            isinstance(node, ast.Expr)
            and isinstance(node.value, ast.Constant)
            and isinstance(node.value.value, str)
        )

    def clean(body: list) -> list:
        out = []
        for i, node in enumerate(body):
            if main_guards and _is_main_guard(node):
                out.extend(clean(node.orelse))  # the else branch runs on import
                continue
            if i == 0 and is_doc(node):
                continue
            # Every statement list, an except handler's and a match case's
            # too (each holds a body of its own), so a function defined in an
            # optional dependency's fallback loses its docstring like any.
            for field in ("body", "orelse", "finalbody"):
                inner = getattr(node, field, None)
                if isinstance(inner, list) and inner and isinstance(inner[0], ast.AST):
                    setattr(node, field, clean(inner))
            for part in (*getattr(node, "handlers", ()), *getattr(node, "cases", ())):
                part.body = clean(part.body)
            out.append(node)
        return out

    tree.body = clean(tree.body)
    return tree


def _import_pairs(tree) -> list[tuple[str, int]]:
    """``(name, level)`` for each module a syntax tree imports, at any depth,
    with ``from pkg import sub`` naming the submodule too."""
    import ast

    pairs: list[tuple[str, int]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            pairs.extend((alias.name, 0) for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            base = node.module or ""
            pairs.append((base, node.level))
            for alias in node.names:
                if alias.name != "*":
                    pairs.append(
                        (f"{base}.{alias.name}" if base else alias.name, node.level)
                    )
    return [(n, lv) for n, lv in pairs if n]


def _resolved(pairs, name: str, is_package: bool, package: str | None = None):
    """``pairs`` as absolute module names, relative ones against the file's own
    package (or ``package``, for a script run with ``python -m``)."""
    if package is None:
        package = name if is_package else name.rpartition(".")[0]
    return _resolve_imports(pairs, package or None)


#: Per-process caches keyed by (path, hash of the bytes), bounded alike. They
#: hold digests and import lists, not syntax trees, so a large project costs
#: little memory in every worker.
_FILE_CACHE: dict = {}
_SCRIPT_CACHE: dict = {}
_FILE_CACHE_MAX = 2048


def _cache_put(cache: dict, key, value) -> None:
    while len(cache) >= _FILE_CACHE_MAX:
        cache.pop(next(iter(cache)))
    cache[key] = value


def _content_key(path: Path) -> tuple[bytes, tuple[str, str]]:
    """A file's bytes and the key the caches use for them: its path and a
    hash of its bytes, not its modification time, which a same-size edit
    within one tick of a coarse file clock (Windows) leaves as it was."""
    data = path.read_bytes()
    return data, (str(path), _short_hash(data))


def _parsed(path: Path):
    """``(digest, imports)`` for a project file, cached: a Python file is
    hashed as its syntax tree without its main block and docstrings (a
    comment, formatting, a docstring or the driver block is not an edit),
    anything else by its bytes. ``imports`` are the ``(name, level)`` pairs
    the stripped tree imports (none for a file that does not parse). Strings
    are hashed as they are: a whole file's digest cannot be guessed back to a
    secret in it without every other byte of the file, and blanking by shape
    hid ordinary settings (``"hf_tiny_random_gpt2"``)."""
    import ast

    data, cache_key = _content_key(path)
    hit = _FILE_CACHE.get(cache_key)
    if hit is not None:
        return hit
    result: tuple[str, list] = (_short_hash(data), [])
    if path.suffix == ".py":
        try:
            tree = _strip_tree(ast.parse(data))
            digest = _short_hash(_canonical_dump(tree).encode())
            result = (digest, _import_pairs(tree))
        except (SyntaxError, ValueError, RecursionError):
            pass
    _cache_put(_FILE_CACHE, cache_key, result)
    return result


def _project_file_of(name: str) -> Path | None:
    """The project's own file for a module name, found without importing it,
    judged by where the file is (not by name: a checkout's ``utils`` stays the
    project's when an installed distribution also provides ``utils``)."""
    if name.partition(".")[0] == "mushin":
        return None
    file = _find_file(name)
    if file is None:
        return None
    try:
        path = Path(file).resolve()
    except OSError:
        return None
    if _foreign_by_path(str(path), name.partition(".")[0]):
        return None
    return path


def _file_entry(name: str):
    """``(key, digest, imports, path)`` for a project module, by its file: the
    same entry whether or not this process has imported it."""
    path = _project_file_of(name)
    if path is None:
        return None
    try:
        digest, imports = _parsed(path)
    except (OSError, ValueError):
        return None
    return f"{name} (file)", digest, imports, path


#: Bounds on one record: project files, and module names looked at (most are
#: the standard library's or installed packages', which cost a lookup each).
_FILES_MAX = 400
_NAMES_MAX = 20_000


def _file_entries(
    names, seen: set | None = None, files_max: int | None = None
) -> tuple[dict[str, str], bool]:
    """Entries for project modules ``names`` and, through their files, every
    project module they import in turn, at any depth (a helper imported inside
    a function, and the constants it imports), each with the packages it is
    in (their ``__init__.py`` runs first); and whether ``files_max`` files
    (``_FILES_MAX``) cut the list short. ``seen``, shared with an earlier
    call, skips the names that call followed. Each file as it is now; one
    that changed since this process first recorded that load of it warns. A
    name that cannot be resolved costs its own entry only: the helpers below
    catch what resolving and reading a file is expected to raise (a module
    that is not there, a file that is not Python), so anything else is a
    failure, and the names it cost are warned about (once per name in a
    process, `_warn_unrecorded_modules`): an edit to them is not compared."""

    out: dict[str, str] = {}
    failed: list[tuple[str, BaseException]] = []
    pending = list(reversed(list(names)))
    seen = set() if seen is None else seen
    files_max = _FILES_MAX if files_max is None else files_max
    foreign_tops: dict[str, bool] = {}
    files = 0
    while pending and files < files_max and len(seen) < _NAMES_MAX:
        current = pending.pop()
        if current in seen:
            continue
        seen.add(current)
        top = current.partition(".")[0]
        if top not in foreign_tops:
            # An installed package (torch) is foreign as a whole: its
            # submodules need no lookup each.
            foreign_tops[top] = _foreign_top(top, loaded_only=True)
        if foreign_tops[top]:
            continue
        # Importing `pkg.models` runs `pkg/__init__.py` first, so a module's
        # packages are code it runs, whether or not it imports from them (a
        # `_target_`, or a task module that imports only the standard library).
        parent = current.rpartition(".")[0]
        if parent and parent not in seen:
            pending.append(parent)
        try:
            found = _file_entry(current)
        except Exception as error:  # noqa: BLE001 - one name's entry, not the record; warned below
            failed.append((current, error))
            continue
        if found is None:
            continue
        files += 1
        key, digest, imports, path = found
        out[key] = _loaded_digest(current, digest)
        is_package = path.name == "__init__.py"
        pending.extend(reversed(_resolved(imports, current, is_package)))
    if failed:
        _warn_unrecorded_modules(failed)
    return out, any(p not in seen for p in pending)


#: The module names `_file_entries` warned it could not record, in this
#: process: each is warned once, however many records reach it.
_MODULES_UNRECORDED_WARNED: list = []


def _warn_unrecorded_modules(failed: list[tuple[str, BaseException]]) -> None:
    """Warn that project modules could not be recorded (their names, and
    the type of the first one's error), once per name in a process."""
    new = [(n, e) for n, e in failed if n not in _MODULES_UNRECORDED_WARNED]
    if not new:
        return
    _MODULES_UNRECORDED_WARNED.extend(n for n, _ in new)
    names = ", ".join(n for n, _ in new)
    warn_best_effort(
        f"resume/cache_dir: project module(s) {names} could not be fingerprinted "
        f"({_error_kind(new[0][1])}), so an edit to them does not invalidate a "
        "resume or a cache_dir entry; use a fresh working_dir after editing them.",
        stacklevel=4,
    )


#: Whether ``typing.get_type_hints`` resolves a definition's own type
#: parameter in its text annotations (a string, or under future annotations)
#: to that parameter: from 3.12.5 on. 3.12.0 to 3.12.4 resolve the module's
#: name of the same name there (#328 review), so the script record counts it,
#: and such a script's digest differs between those versions and later ones.
_OWN_TYPE_PARAMS_RESOLVE = sys.version_info >= (3, 12, 5)


def _imports_for_effect(tree) -> list:
    """The import statements of a script, at any depth, of project modules
    whose names nothing in the script reads. ``import pkg.models`` binds
    ``pkg``: it is read where ``pkg.models`` is spelled, or ``pkg`` alone."""
    import ast

    def spelled(node) -> str | None:
        if isinstance(node, ast.Name):
            return node.id
        if isinstance(node, ast.Attribute):
            value = spelled(node.value)
            return value and f"{value}.{node.attr}"
        return None

    imports: list = []
    read: set[str] = set()
    pending = [tree]
    while pending:
        node = pending.pop()
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            imports.append(node)
        elif isinstance(node, ast.If) and spelled(node.test) in (
            "TYPE_CHECKING",
            "typing.TYPE_CHECKING",
        ):
            pending += node.orelse
            continue
        elif (name := spelled(node)) is not None:
            if not isinstance(node.ctx, ast.Store):
                read.add(name)
            continue
        pending += ast.iter_child_nodes(node)

    def reads(name: str) -> bool:
        return any(f"{r}.".startswith(f"{name}.") for r in read) or any(
            f"{name}.".startswith(f"{r}.") for r in read
        )

    found = []
    for node in imports:
        if isinstance(node, ast.Import):
            aliases = [
                alias
                for alias in node.names
                if not reads(alias.asname or alias.name)
                and _project_file_of(alias.name) is not None
            ]
            if len(aliases) == len(node.names):
                found.append(node)
            elif aliases:
                found.append(ast.copy_location(ast.Import(names=aliases), node))
        elif (
            node.module != "__future__"
            and not any(a.name == "*" or reads(a.asname or a.name) for a in node.names)
            # A relative import is of the script's own package.
            and (node.level or _project_file_of(node.module) is not None)
        ):
            found.append(node)
    return found


def _script_digest(path: Path, roots: frozenset[str]):
    """``(digest, imports)`` for a driver script whose top-level names
    ``roots`` define the task (the class or function holding it,
    ``pre_task``, a ``_target_``): what those definitions can reach by name in
    the script, so the resilience loop (extend the grid, add a print, resume)
    is not an edit. Counted: the statements defining ``roots``, every
    statement, in the main block too, that binds a name counted code reads as
    a global (function parameters and locals do not count: the script's symbol
    table says which names are global, for a function defined with ``def``
    in a top-level block, an ``if``'s, a ``try``'s, a ``with``'s, a loop's
    or a ``match``'s, as for a top-level one, #323; the main block's own
    statements are top-level ones; a class in a block, and a function in one
    that holds a class, is walked whole, as main walked it, so their locals
    may count, as may a lambda's parameters and a comprehension's variables,
    at the top level as in a block, and, on 3.11 to 3.13, whose symbol table
    lists them as read, the names in a function's local annotation), a star
    import (it
    may bind any name),
    and a decorated definition whose decorator registers it somewhere counted
    code reads (``@register`` defined in the script, or an alias of it,
    writing the ``MODELS`` the task reads)
    or comes from a project module; not one whose decorators are foreign
    (``@click.command()``, ``@hydra.main``, ``@dataclass``). So does the
    import of a project module whose name nothing in the script reads,
    wherever it stands: it is there for what the import does (it registers
    the models), and an unused import costs a recompute too many. Not one
    under ``if TYPE_CHECKING:``, which never runs. A ``__future__``
    import always counts. A main block's body and its ``else`` (which runs
    where the script is imported, as in a spawn child) both count, the
    ``else`` marked as such. A name is bound by the statements
    that bind it in the module's scope (a ``match`` capture does; a
    comprehension's variable, a nested function's local and an annotation
    without a value do not). Not counted: statements that
    only do something (a call, the run call, an attribute or item set) and
    what only they read (``GRID``, ``ds = exp.run(...)``). An annotation
    kept as text (a string, or any under ``from __future__ import
    annotations``) reads the names in it, since whatever reads type hints
    evaluates that text against the module; a function's local annotation,
    never evaluated, reads none. So does a string a hint reader resolves in
    a type alias an annotation names (#329), where its value is written as a
    type expression: ``Alias = list['T']``, ``typing.Optional['T']``, a
    generic class ``Box['T']``, a typing form's call (a functional
    ``NamedTuple``'s field types, a ``TypeVar``'s bound), a union, through
    other aliases too, and a string only beside ``|``, in one declared
    ``TypeAlias`` or in a ``type`` statement. A ``Literal`` value and
    ``Annotated``'s notes are values, read as none. In an alias's value, so
    is what a typing form takes as a value (``NewType('grid', int)``'s
    name, a field's name) and anything that is no type expression (a dict,
    a lookup ``SAMPLERS[MODE]``, a plain call ``namedtuple('Result',
    ['lr'])``, a bare string ``MODE = 'grid'``); in an annotation every
    other string is a reference, a call's included (``opt('T')``,
    ``NewType('grid', int)``), as main read it. Not followed: an
    alias or a typing form only code reaches (pydantic's
    ``TypeAdapter(Alias)``, ``get_type_hints(Row)`` in the task's body), an
    alias reached as an attribute (``Outer.Alias``), built by a call
    (``Alias = opt('T')``, ``TypeAliasType(...)``), bound in a function's
    body (a nested function's annotation can name one), written as a plain
    string (``Alias = 'list[T]'`` without ``TypeAlias``), subscripting a
    generic imported from another library, or stored in a container
    (``D = {'a': list['T']}``), subscripting a class generic only through
    its own ``__class_getitem__``, a decorated or rebound one, or a typing
    name imported under another name or by a star import, a functional form
    a counted class only
    inherits from (``class Row(Base)`` with ``Base = TypedDict(...)``,
    though a ``class Base(TypedDict)`` statement counts), a form's field
    spec given through a name (``NamedTuple('Row', FIELDS)``), or a typing
    form spelled through an alias of its name, or rebound at run time by
    no store the script holds (``setattr(typing, 'NewType', f)``, ``exec``),
    which is read as the typing form; a store into a typing module or into
    ``globals()`` makes every form a plain call. And a value nested in a
    type that the record cannot tell from one (a subscript of a class or
    import rebound in a scope it does not track, a lookup the class itself
    defines, an inline dict's method call) may have its key read, and a
    class body's annotation reads the module's name even where the class
    binds it (``x: 'grid'`` beside ``grid = int``, which
    ``typing.get_type_hints`` resolves in the class first): a recompute too
    many, never a stale reuse. A class body's read of a name it binds too,
    which it reads from the module until a binding in it runs (``lr = lr``,
    ``lr += [3]``, ``for lr in lr``), counts wherever the class is (#336,
    ``class_body_reads``), as does any read of a name the body can unbind
    (``del``, an ``except`` handler's name, outside the handler that binds
    it) and a comprehension's read of one; after a binding that runs only in
    some branches (a ``try`` that binds it in each), it counts too: a
    recompute too many.
    ``imports`` are those of what counts."""
    source, content = _content_key(path)
    cache_key = (*content, tuple(sorted(roots)))
    result = _SCRIPT_CACHE.get(cache_key)
    if result is None:
        module = _counted(source, path, roots)
        result = (_short_hash(_canonical_dump(module).encode()), _import_pairs(module))
        _cache_put(_SCRIPT_CACHE, cache_key, result)
    return result


def _counted(source: bytes, path: Path, roots: frozenset[str], main: bool = True):
    """The statements of ``path``, whose text is ``source``, that count for its
    top-level names ``roots`` (`_script_digest` says which), as a module's syntax
    tree, each where it stands in the file. ``main=False`` leaves out the main
    block, which does not run where the file is imported."""
    import ast
    import copy
    import symtable
    import warnings

    tree = ast.parse(source)
    defs = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
    type_alias = getattr(ast, "TypeAlias", ())  # a `type` statement, 3.12+

    # The globals each top-level function or class body reads, by its name.
    # The bytes, so a byte order mark or a coding cookie is honored.
    table = symtable.symtable(source, str(path), "exec")
    scope_reads: dict[str, set[str]] = {}
    # And each by its name and first line, for a function in a block (#323):
    # one scope, where the name holds every scope so named.
    scope_at: dict[tuple[str, int], set[str]] = {}
    for child in table.get_children():
        # Every scope by its name: on 3.12+ a generic definition (`def f[T]`)
        # is a type-parameter scope named like it, holding the function's.
        names = scope_reads.setdefault(child.get_name(), set())
        here = scope_at.setdefault((child.get_name(), child.get_lineno()), set())
        stack = [child]
        while stack:
            t = stack.pop()
            stack.extend(t.get_children())
            found = {
                sym.get_name()
                for sym in t.get_symbols()
                if sym.is_referenced() and sym.is_global()
            }
            names |= found
            here |= found

    # Each class body's own names, by the class's name and first line: those
    # it binds, which it reads from the module until a binding runs (#336).
    # A class table only: on 3.12+ a generic class's type-parameter scope is
    # named like it too.
    class_locals: dict[tuple[str, int], set[str]] = {}
    pending_tables = [table]
    while pending_tables:
        t = pending_tables.pop()
        pending_tables.extend(t.get_children())
        if t.get_type() == "class":
            class_locals[(t.get_name(), t.get_lineno())] = {
                sym.get_name()
                for sym in t.get_symbols()
                if sym.is_local() and not sym.is_global()
            }

    def loads(nodes) -> set[str]:
        return {
            sub.id
            for node in nodes
            for sub in ast.walk(node)
            if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Load)
        }

    # Under `from __future__ import annotations` every annotation is kept as
    # its text, so the symbol table sees no annotation read at all.
    future_annotations = any(
        isinstance(n, ast.ImportFrom)
        and n.module == "__future__"
        and any(alias.name == "annotations" for alias in n.names)
        for n in tree.body
    )

    def spelled(node) -> str | None:
        """The name ``node`` is spelled with, bare or as an attribute
        (``Literal``, ``typing.Literal``)."""
        if isinstance(node, ast.Attribute):
            return node.attr
        return getattr(node, "id", None)

    # The typing forms that take some strings as values (a name, a field's
    # name, a key) and some as types (``call_parts``).
    var_forms = ("TypeVar",)
    field_forms = ("NamedTuple", "TypedDict", "make_dataclass")
    forms = frozenset({"ForwardRef", "NewType", *var_forms, *field_forms})

    def spec_parts(kind: str, node) -> list:
        """The parts (as ``call_parts`` gives them) of field spec ``node`` of
        ``kind``: ``fields`` (a functional ``NamedTuple``'s or
        ``make_dataclass``'s list), ``field`` (one of its items: ``(name,
        type)``, ``(name, type, field)``, a list of those, or
        make_dataclass's bare name) or ``dict`` (a ``TypedDict``'s). A
        field's type and a dict's values are references; a field's name, its
        ``field(...)`` and a key are values. Only a spec written out where
        the form is called has that shape. Any other expression there (a
        name, ``*BASE``, ``**BASE``, a comprehension, a call) names no
        alias, so what a name holds is not followed (#334 review: following
        it as a spec failed three review rounds), and its strings are
        values. A form is read by place only in an alias's value
        (``call_parts``)."""
        if kind == "fields" and isinstance(node, (ast.List, ast.Tuple)):
            return [p for item in node.elts for p in spec_parts("field", item)]
        if kind == "field":
            if isinstance(node, (ast.Tuple, ast.List)) and node.elts:
                if any(isinstance(e, ast.Starred) for e in node.elts):
                    # An unpacked item moves the type out of its place.
                    return [(node, False, False)]
                return [(e, j == 1, j == 1) for j, e in enumerate(node.elts)]
            if isinstance(node, ast.Constant):
                return [(node, False, False)]  # make_dataclass's bare name
        if kind == "dict" and isinstance(node, ast.Dict):
            parts: list = []
            for key, value in zip(node.keys, node.values, strict=True):
                if key is None:  # `**BASE`
                    parts += spec_parts("dict", value)
                else:
                    parts += [(key, False, False), (value, True, True)]
            return parts
        return [(node, False, False)]

    def call_parts(call, opaque: bool) -> list:
        """``(argument, whether its strings are references, whether its names
        can name a type alias)`` for each argument of ``call``. In an
        annotation every string a call is given is a reference, as main read
        it: a call can return a forward reference a hint reader resolves
        (``opt('T')`` returning ``Optional['T']``), and reading a typing
        form's value positions there would make each call taken for a form
        by mistake a missed edit (#334 review). In a type alias's value
        (``opaque``), where main read nothing, a call that is no typing form
        is a value, its names naming no alias (``Result =
        namedtuple('Result', ['lr'])``, an ``Enum``'s members), and a typing
        form's arguments are read by their place: the name ``NewType``, a
        ``TypeVar`` or a functional ``NamedTuple``,
        ``TypedDict`` or ``make_dataclass`` is given, a field's name, a
        ``TypedDict`` key, and the options and flags of each are values
        (#323, #329), and name nothing a type could either. Its types (field
        types, a ``TypeVar``'s constraints, ``bound=`` and ``default=``,
        ``ForwardRef``'s argument, ``NewType``'s supertype) are references.
        An unpacked argument (``*args``, ``**kw``) has no place the record
        can know, so every string in such a call is a reference. A callable
        of a form's name that is not the typing form (``def NewType``, an
        import from elsewhere) is a plain call (``form_of``)."""
        form = form_of(call) if opaque else None
        args, keywords = call.args, call.keywords
        everything = [*args, *(k.value for k in keywords)]
        if form is None:
            return [(a, not opaque, not opaque) for a in everything]
        if any(isinstance(a, ast.Starred) for a in args) or any(
            k.arg is None for k in keywords
        ):
            return [(a, True, True) for a in everything]
        parts: list = []
        if form == "ForwardRef":
            parts += [(a, i == 0, i == 0) for i, a in enumerate(args)]
            parts += [(k.value, k.arg == "arg", k.arg == "arg") for k in keywords]
        elif form == "NewType":
            parts += [(a, i > 0, i > 0) for i, a in enumerate(args)]
            parts += [(k.value, k.arg == "tp", k.arg == "tp") for k in keywords]
        elif form in var_forms:
            parts += [(a, i > 0, i > 0) for i, a in enumerate(args)]
            parts += [
                (k.value, k.arg in ("bound", "default"), k.arg in ("bound", "default"))
                for k in keywords
            ]
        else:
            kind = "dict" if form == "TypedDict" else "fields"
            for i, a in enumerate(args):
                if i == 1:
                    parts += spec_parts(kind, a)
                else:
                    parts.append((a, False, False))  # the class's name
            for k in keywords:
                if form != "make_dataclass":
                    # NamedTuple's and TypedDict's keyword fields.
                    parts.append((k.value, True, True))
                elif k.arg == "fields":
                    parts += spec_parts(kind, k.value)
                elif k.arg == "bases":  # types, a generated base's fields too
                    parts.append((k.value, True, True))
                else:  # its options (`namespace=`, `module=`)
                    parts.append((k.value, False, False))
        return parts

    def annotation_names(
        exprs,
        own: set[str],
        as_text: bool | None = None,
        alias: bool = False,
        shadow: frozenset = frozenset(),
    ) -> tuple[set[str], set[str]]:
        """``(read, named)`` for annotations ``exprs`` (each a node, or a
        ``call_parts`` part), or with ``alias`` for a type alias's value,
        where a call that is no typing form is opaque. ``read``: the names
        they read when something evaluates their text later, against the
        module's globals (``typing.get_type_hints``, hydra-zen's ``builds``,
        a dataclass's field types; #324): every name inside a string
        (``'T'``, ``list['T']``), parsed as that evaluation parses it, and
        with ``as_text`` (by default: under future annotations) every name
        outside one too. Without it a name outside a string is evaluated
        where it stands, and the symbol table counts it there, scope-aware.
        ``named``: every name they name, evaluated or as text, but in a
        value or a dotted name (``os`` of ``os.PathLike``): the type aliases
        whose own strings a hint reader resolves too (``alias_pairs``,
        #329). ``own`` are the
        type parameters of the definition they belong to, which the text
        names instead (``_OWN_TYPE_PARAMS_RESOLVE``).

        A string in ``Literal[...]``, in ``Annotated[...]`` after its type,
        or where a typing form takes a value (``NewType('grid', int)``, see
        ``call_parts``), is a value no reader resolves, so it names nothing:
        counting `Literal['grid']` would make the run's `grid` the task's
        code, and extending the grid an edit. A name there is still read
        (``Literal[Color.RED]``), but names no alias in ``Literal`` or
        ``Annotated``'s notes, which hold no type. Spelled otherwise (an
        alias of ``Literal``), its strings are read: a recompute too many at
        most."""
        found: set[str] = set()
        named: set[str] = set()
        start = future_annotations if as_text is None else as_text
        # (node, whether its bare names are read as text, whether its
        # strings are references, whether its names can name an alias,
        # strings parsed to reach it): a string can hold a string
        # (`"list['T']"`).
        stack = []
        for e in exprs:
            node, is_ref, is_type = e if isinstance(e, tuple) else (e, True, True)
            if node is not None:
                stack.append((node, start, is_ref, is_type, 0))
        while stack:
            node, text, refs, typed, depth = stack.pop()
            if isinstance(node, ast.Name):
                if isinstance(node.ctx, ast.Load):
                    if text:
                        found.add(node.id)
                    if typed:
                        named.add(node.id)
                continue
            if isinstance(node, ast.Constant):
                if refs and isinstance(node.value, str) and depth < 8:
                    source = node.value.strip()
                    # `'*Ts'` (PEP 646) is read as `ForwardRef` reads it:
                    # `(*Ts,)`.
                    if source.startswith("*"):
                        source = f"({source},)"
                    try:
                        with warnings.catch_warnings():
                            # Only its names matter: an escape in a literal
                            # inside it (`'\d'`) would warn, from no file.
                            warnings.simplefilter("ignore")
                            parsed = ast.parse(source, mode="eval")
                    except (
                        SyntaxError,
                        ValueError,
                        RecursionError,
                        MemoryError,  # the parser past its depth guard
                        OverflowError,
                    ):
                        continue  # not Python: it names nothing
                    stack.append((parsed.body, True, True, typed, depth + 1))
                continue
            if isinstance(node, ast.Call):
                opaque = alias and form_of(node) is None
                stack.append((node.func, text, refs, typed and not opaque, depth))
                stack.extend(
                    (part, text, refs and is_ref, typed and is_type, depth)
                    for part, is_ref, is_type in call_parts(node, alias)
                )
                continue
            if isinstance(node, ast.Subscript):
                head = node.value
                head_name = spelled(head)
                types, values = [head], []
                if head_name == "Literal":
                    values = [node.slice]
                elif (
                    head_name == "Annotated"
                    and isinstance(node.slice, ast.Tuple)
                    and len(node.slice.elts) > 1
                ):
                    types.append(node.slice.elts[0])
                    values = node.slice.elts[1:]
                if values:
                    stack.extend((t, text, refs, typed, depth) for t in types)
                    stack.extend((v, text, False, False, depth) for v in values)
                    continue
                if alias and not type_subscript(node, shadow):
                    # A lookup in a type alias's value is no type, at any
                    # depth (`list[TYPES['grid']]`; #334 review).
                    stack.extend(
                        (c, text, False, False, depth)
                        for c in ast.iter_child_nodes(node)
                    )
                    continue
            if alias and isinstance(node, ast.comprehension):
                # What a comprehension iterates over is no type
                # (`Union[*(SAMPLERS[k] for k in ('grid', 'random'))]`).
                stack.extend(
                    (c, text, False, False, depth) for c in (node.iter, *node.ifs)
                )
                continue
            if alias and isinstance(node, ast.IfExp):
                # Its test holds no type (`A if MODE == 'grid' else B`).
                stack.append((node.test, text, False, False, depth))
                stack.extend(
                    (c, text, refs, typed, depth) for c in (node.body, node.orelse)
                )
                continue
            if alias and isinstance(node, ast.Compare):
                stack.extend(
                    (c, text, False, False, depth) for c in ast.iter_child_nodes(node)
                )
                continue
            if isinstance(node, ast.Attribute):
                # A dotted name names no alias: not `Outer.Alias` (not
                # followed), nor `os` of `os.PathLike` (#334 review).
                stack.append((node.value, text, refs, False, depth))
                continue
            stack.extend(
                (c, text, refs, typed, depth) for c in ast.iter_child_nodes(node)
            )
        if _OWN_TYPE_PARAMS_RESOLVE:
            return found - own, named - own
        return found, named

    def hint_reads(node) -> tuple[set[str], set[str]]:
        """``annotation_names`` of every annotation that statement ``node``
        keeps: each function's parameters and return, at any depth (a
        method, a nested function), and the annotated names of a class body
        or of the module. Not a function body's own annotated names, which
        are never evaluated. Each counts the type parameters of its own
        definition as its own only, as ``typing.get_type_hints`` does (3.12.5+):
        a generic class's `T` in a method's annotation is the module's `T`."""
        found: set[str] = set()
        named: set[str] = set()
        # (node, whether it is in a function body, the type parameters of
        # the class whose body it is in)
        stack: list = [(node, False, set())]
        while stack:
            n, in_function, own = stack.pop()
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
                a = n.args
                params = [*a.posonlyargs, *a.args, *a.kwonlyargs, a.vararg, a.kwarg]
                more, more_named = annotation_names(
                    [p.annotation for p in params if p is not None] + [n.returns],
                    {p.name for p in getattr(n, "type_params", ())},
                )
                found |= more
                named |= more_named
                stack.extend((s, True, set()) for s in n.body)
                continue
            if isinstance(n, ast.ClassDef):
                body_own = {p.name for p in getattr(n, "type_params", ())}
                stack.extend((s, False, body_own) for s in n.body)
                continue
            if isinstance(n, ast.AnnAssign) and not in_function:
                more, more_named = annotation_names([n.annotation], own)
                found |= more
                named |= more_named
            # Statements only: a definition cannot sit in an expression.
            stack.extend(
                (c, in_function, own)
                for c in ast.iter_child_nodes(n)
                if isinstance(c, (ast.stmt, ast.excepthandler, ast.match_case))
            )
        return found, named

    # What a type expression can subscript or be dotted from: the builtin
    # generics, what the script imports from the typing modules, the classes
    # the generic classes it defines (`Box['T']`), and the typing modules it
    # imports (`typing.Optional['T']`, `t.List['T']`).
    typing_modules = ("typing", "typing_extensions", "collections", "collections.abc")
    type_heads = {"list", "dict", "tuple", "set", "frozenset", "type"}
    type_modules: set[str] = set()
    # By the scope that binds them: the module's, in its blocks too, not a
    # function's or a class's own (a nested class, a class-level import), which
    # is no head for the module's names (#334 review).
    # A head the module also binds another way (`Registry = Registry()`, a
    # decorator that returns an instance, `list = {...}`) may be a lookup:
    # the names so bound are no heads.
    rebound: set[str] = set()
    comps = (ast.Lambda, ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)
    scan: list = [tree]
    while scan:
        sub = scan.pop()
        if not isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            scan.extend(
                c
                for c in ast.iter_child_nodes(sub)
                if isinstance(c, (ast.stmt, ast.excepthandler, ast.match_case))
            )
        if isinstance(sub, ast.ClassDef):
            # A class a subscript specializes: generic by its type
            # parameters or a subscripted base (`Generic[V]`); not an Enum,
            # whose `Samplers['grid']` is a member, nor a class whose own
            # `__class_getitem__`, or a metaclass's `__getitem__`, may be a
            # lookup too (#334 review).
            generic = getattr(sub, "type_params", ()) or any(
                isinstance(b, ast.Subscript) for b in sub.bases
            )
            body_names: set[str] = set()
            for s in sub.body:
                if isinstance(s, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    body_names.add(s.name)
                elif isinstance(s, ast.Assign):
                    body_names.update(
                        x.id for x in s.targets if isinstance(x, ast.Name)
                    )
                elif isinstance(s, ast.AnnAssign) and isinstance(s.target, ast.Name):
                    body_names.add(s.target.id)
            own_getitem = "__class_getitem__" in body_names
            if generic and not (sub.decorator_list or sub.keywords or own_getitem):
                type_heads.add(sub.name)
            else:
                rebound.add(sub.name)
        elif (
            isinstance(sub, ast.ImportFrom)
            and sub.level == 0
            and sub.module in typing_modules
        ):
            # Under its own name only: `Literal as L` would make `L[...]` a
            # type whose values are read (#334 review).
            for alias in sub.names:
                if alias.asname is None:
                    type_heads.add(alias.name)
                else:
                    rebound.add(alias.asname)
        elif isinstance(sub, (ast.Import, ast.ImportFrom)):
            for alias in sub.names:
                bound = alias.asname or alias.name.partition(".")[0]
                if isinstance(sub, ast.Import) and alias.name in typing_modules:
                    type_modules.add(bound)
                elif alias.name != "*":
                    rebound.add(bound)
        elif isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef)):
            rebound.add(sub.name)
        elif isinstance(sub, ast.excepthandler):
            if sub.name:
                rebound.add(sub.name)
        else:
            exprs = [
                c
                for c in ast.iter_child_nodes(sub)
                if not isinstance(c, (ast.stmt, ast.excepthandler, ast.match_case))
            ]
            while exprs:
                e = exprs.pop()
                if isinstance(e, comps):
                    continue  # its names are its own
                if isinstance(e, ast.Name) and not isinstance(e.ctx, ast.Load):
                    rebound.add(e.id)
                elif isinstance(e, (ast.MatchAs, ast.MatchStar)) and e.name:
                    rebound.add(e.name)
                elif isinstance(e, ast.MatchMapping) and e.rest:
                    rebound.add(e.rest)
                exprs.extend(ast.iter_child_nodes(e))
    type_heads -= rebound
    type_modules -= rebound  # `typing = Registry`

    # A typing form by how the script binds its name, not by its spelling
    # (#334 review): a bare name only when every binding of it in the script
    # is an import of that form from a typing module (or `dataclasses`), a
    # dotted one only on such an imported module (`typing.NewType`). Another
    # callable of a form's name (`def NewType`, `NewType = opt`, an import
    # from elsewhere) is a plain call.
    form_modules = (*typing_modules, "dataclasses")
    form_names: set[str] = set()
    plain_names: set[str] = set()
    form_roots: set[str] = set()
    # A star import from another module may bind any name, a typing
    # module's name included (#334 review).
    foreign_star = False
    store_roots: set[str] = set()
    namespace_store = False
    type_param_nodes = tuple(
        getattr(ast, kind)
        for kind in ("TypeVar", "ParamSpec", "TypeVarTuple")
        if hasattr(ast, kind)
    )
    for sub in ast.walk(tree):
        if isinstance(sub, ast.ImportFrom):
            from_typing = sub.level == 0 and sub.module in form_modules
            for alias in sub.names:
                if alias.name == "*":
                    (form_names if from_typing else plain_names).update(forms)
                    foreign_star = foreign_star or not from_typing
                elif from_typing and alias.name in forms and not alias.asname:
                    form_names.add(alias.name)
                else:
                    plain_names.add(alias.asname or alias.name)
        elif isinstance(sub, ast.Import):
            for alias in sub.names:
                bound = alias.asname or alias.name.partition(".")[0]
                if alias.name in form_modules:
                    form_roots.add(bound)
                else:
                    plain_names.add(bound)
        elif isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            plain_names.add(sub.name)
        elif isinstance(sub, ast.arg):
            plain_names.add(sub.arg)
        elif isinstance(sub, ast.Name) and not isinstance(sub.ctx, ast.Load):
            plain_names.add(sub.id)
        elif isinstance(sub, ast.excepthandler) and sub.name:
            plain_names.add(sub.name)  # `except E as NewType`
        elif isinstance(sub, (ast.MatchAs, ast.MatchStar)) and sub.name:
            plain_names.add(sub.name)  # `case NewType:`
        elif isinstance(sub, ast.MatchMapping) and sub.rest:
            plain_names.add(sub.rest)
        elif type_param_nodes and isinstance(sub, type_param_nodes):
            plain_names.add(sub.name)  # `def f[NewType]()`
        elif isinstance(sub, (ast.Attribute, ast.Subscript)) and not isinstance(
            sub.ctx, ast.Load
        ):
            # A store into a namespace: onto a module's attribute or item
            # (`typing.NewType = f`, `typing.__dict__[k] = f`), or into
            # `globals()`, `locals()` or `vars(...)`.
            root = sub.value
            while isinstance(root, (ast.Attribute, ast.Subscript)):
                root = root.value
            if isinstance(root, ast.Name):
                store_roots.add(root.id)
            elif isinstance(root, ast.Call) and spelled(root.func) in (
                "globals",
                "locals",
                "vars",
            ):
                namespace_store = True
    # A store into a typing module, or into a namespace by key, may replace a
    # form under any of its names: every form is then a plain call, read as
    # main read it (#334 review).
    if namespace_store or store_roots & form_roots:
        plain_names |= form_roots | forms
    if foreign_star:
        plain_names |= form_roots

    def form_of(call) -> str | None:
        """The typing form ``call`` calls, or None (see ``form_names``)."""
        func = call.func
        if isinstance(func, ast.Name):
            name = func.id
            known = name in form_names and name not in plain_names
            return name if known and name in forms else None
        if (
            isinstance(func, ast.Attribute)
            and func.attr in forms
            and isinstance(func.value, ast.Name)
            and func.value.id in form_roots
            # A typing module's name the script also binds otherwise (a
            # parameter `typing=Factory`) may be something else there.
            and func.value.id not in plain_names
        ):
            return func.attr
        return None

    def type_subscript(node, shadow: frozenset = frozenset()) -> bool:
        """Whether subscript ``node`` subscripts a type head (``list['T']``,
        ``typing.Optional['T']``, a generic script class ``Box['T']``), not
        a value (``TYPES['grid']``, ``SAMPLERS[MODE]``, an Enum member).
        ``shadow``: the names the class body around it binds, which there
        are its own, not the module's heads (``Registry = Registry()``)."""
        head = node.value
        root = head
        while isinstance(root, ast.Attribute):
            root = root.value
        if isinstance(head, ast.Name):
            return head.id in type_heads and head.id not in shadow
        return (
            head is not root
            and isinstance(root, ast.Name)
            and root.id in type_modules
            and root.id not in shadow
        )

    def type_parts(value, declared: bool, shadow: frozenset = frozenset()) -> list:
        """The parts of a bound value written as a type expression, which the
        alias walk reads (#334 review): a subscript of a type head
        (``list['T']``, ``typing.Optional['T']``, a generic script class
        ``Box['T']``), a typing form's call, each operand of a union, a name or a
        dotted name, each item of a tuple or list, the branches of an ``if``
        expression, and a string only beside ``|`` (``List[int] | 'T'``) or
        where the binding is ``declared`` a type alias (``Alias: TypeAlias =
        'T'``, a ``type`` statement). Any
        other value (a dict, a lookup ``SAMPLERS[MODE]``, a plain call, a
        bare string ``MODE = 'grid'``) is not a type, and its strings are
        not read: whatever spells the run's grid there stays a value. Not
        followed so: a generic imported from elsewhere (``Box['T']`` with
        ``from lib import Box``), or a type stored in a container."""
        out: list = []
        # (part, whether a string there is a type): a union's operand is
        # (`List[int] | 'T'`), as is a declared alias's whole value.
        stack = [(value, declared)]
        while stack:
            v, strings = stack.pop()
            if isinstance(v, ast.Subscript):
                if type_subscript(v, shadow):
                    out.append(v)
            elif isinstance(v, ast.Call):
                if form_of(v) is not None:
                    out.append(v)
            elif isinstance(v, ast.BinOp):
                # Each operand of a union, checked alone: a dict merged with
                # `|` is no type (`BASE | {'search': 'grid'}`).
                if isinstance(v.op, ast.BitOr):
                    stack.extend(((v.left, True), (v.right, True)))
            elif isinstance(v, (ast.Name, ast.Attribute)):
                out.append(v)
            elif isinstance(v, ast.Constant):
                if strings and isinstance(v.value, str):
                    out.append(v)
            elif isinstance(v, (ast.Tuple, ast.List)):
                stack.extend((e, strings) for e in v.elts)
            elif isinstance(v, ast.IfExp):
                stack.extend(((v.body, strings), (v.orelse, strings)))
        return out

    def alias_pairs(node) -> list:
        """``(names, value, own, declared)`` for each assignment statement
        ``node`` makes in a block or a class body, not in a function's body:
        a type alias is a name bound to a type, so a hint reader resolves the
        strings in its value as in an annotation (``Alias = list['T']``,
        ``Alias = 'list[T]'``; #329). The record walks a value once an
        annotation, or an alias's value, names one of its ``names`` (``named``
        of ``annotation_names``), or always when it is ``declared`` one
        (``Alias: TypeAlias = ...``). A class body's counts:
        ``get_type_hints(cls)`` reads the class's namespace first. All the
        value is walked, under a tuple target too: a recompute too many at
        most. An item set counts for its container (``REG['a'] = list['T']``
        for ``REG``): an annotation reading ``REG['a']`` gets what it stores;
        an attribute set counts for none, nor do the names in an index. Of
        a value, only what is written as a type expression is read
        (``type_parts``). ``own``: a ``type`` statement's type parameters
        (it is ``declared`` a type alias); a generic class's are not its
        body's aliases' own, as a method's annotation reads them against the
        module. Not followed: an
        alias only code reaches (pydantic's ``TypeAdapter(Alias)``), or a
        function's own (a function nested in it can name one; #334 review)."""
        found: list = []
        # (statement, the names the innermost class body around it binds)
        stack: list = [(node, frozenset())]
        while stack:
            n, shadow = stack.pop()
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue  # its body's names are its own
            if isinstance(n, ast.ClassDef):
                # Not its type parameters: a method's annotation naming an
                # alias of its body resolves the alias's `T` against the
                # module (`get_type_hints(cls.method)`; #334 review). A name
                # its body binds is its own there, not a module head.
                shadow = frozenset(name for s in n.body for name in scope_binds(s))
            if isinstance(n, ast.Assign):
                names: set[str] = set()
                targets = list(n.targets)
                while targets:
                    target = targets.pop()
                    while isinstance(target, ast.Subscript):
                        target = target.value  # an item set: its container
                    if isinstance(target, ast.Starred):
                        targets.append(target.value)
                    elif isinstance(target, (ast.Tuple, ast.List)):
                        targets.extend(target.elts)
                    elif isinstance(target, ast.Name):
                        names.add(target.id)
                found.append((names, n.value, set(), False, shadow))
            elif isinstance(n, ast.AnnAssign) and n.value is not None:
                names = {n.target.id} if isinstance(n.target, ast.Name) else set()
                declared = spelled(n.annotation) == "TypeAlias"
                found.append((names, n.value, set(), declared, shadow))
            elif isinstance(n, getattr(ast, "TypeAlias", ())):  # `type A = ...`
                params = {p.name for p in n.type_params}
                found.append(({n.name.id}, n.value, params, True, shadow))
            # Statements only: a definition cannot sit in an expression.
            stack.extend(
                (c, shadow)
                for c in ast.iter_child_nodes(n)
                if isinstance(c, (ast.stmt, ast.excepthandler, ast.match_case))
            )
        return found

    read_cache: dict[int, set[str]] = {}
    full_cache: dict[int, set[str]] = {}
    hint_cache: dict[int, tuple[set[str], set[str]]] = {}
    pair_cache: dict[int, list] = {}

    def reads(node) -> set[str]:
        hit = read_cache.get(id(node))
        if hit is None:
            hit = read_cache[id(node)] = _reads(node)
        return hit

    def hints(node) -> tuple[set[str], set[str]]:
        hit = hint_cache.get(id(node))
        if hit is None:
            hit = hint_cache[id(node)] = hint_reads(node)
        return hit

    def pairs(node) -> list:
        hit = pair_cache.get(id(node))
        if hit is None:
            hit = pair_cache[id(node)] = alias_pairs(node)
        return hit

    def full_reads(node) -> set[str]:
        """``reads`` and what the statement's hints read as text
        (``hint_reads``): what the record follows. Neither the symbol
        table nor ``_reads``'s walk reads an annotation kept as text (future
        annotations, or a string), a method's, a nested function's or a
        class body's. The registering-decorator rule compares code only
        (``reads``): a wrapper's `-> dict` registers nothing."""
        hit = full_cache.get(id(node))
        if hit is None:
            hit = full_cache[id(node)] = reads(node) | hints(node)[0]
        return hit

    def header_reads(node) -> set[str]:
        """What a definition's header reads: its decorators and defaults
        where it stands, its annotations (a function's) or bases and keywords
        (a class's) without its own type parameters (3.12+, `def f[T]`), which
        are what `T` names there, not the module's `T` (#315). The symbol
        table knows; a syntax walk does not, so it drops them there. Three
        other lists of a definition's header parts read them for other
        purposes, and differ on purpose: ``run_here`` what binds where the
        definition stands (no annotations), ``scope_binds`` the names a walrus
        binds there, and the module's ``_outer_parts`` what a notebook
        definition reads where it stands (type parameters' bounds too)."""
        own = {p.name for p in getattr(node, "type_params", ())}
        # Evaluated where it is defined: decorators, defaults.
        outer = list(node.decorator_list)
        if isinstance(node, ast.ClassDef):
            # A generic class's bases and keywords are in its type-parameter
            # scope.
            inner = node.bases + [k.value for k in node.keywords]
        else:
            outer += node.args.defaults + [
                d for d in node.args.kw_defaults if d is not None
            ]
            a = node.args
            params = [*a.posonlyargs, *a.args, *a.kwonlyargs, a.vararg, a.kwarg]
            # A generic function's annotations are in its type-parameter
            # scope.
            inner = [arg.annotation for arg in params if arg and arg.annotation]
            if node.returns is not None:
                inner.append(node.returns)
        return loads(outer) | (loads(inner) - own)

    def _reads(node) -> set[str]:
        return code_reads(node) | class_body_reads(node)

    def class_body_reads(node) -> set[str]:
        """The module names a class body anywhere in ``node`` may read
        before binding them (#336). A class body evaluates a name it binds
        by LOAD_NAME: its own namespace, then the module's, so until a
        binding in the body has run it reads the module's (``lr = lr``,
        ``lr += [3]``, ``for lr in lr``, a read after a binding inside an
        ``if``). The symbol table calls such a name the class's and a syntax
        walk sees an augmented target as a store, so neither counts it.

        A read counts unless a binding that always runs before it covers it:
        a statement earlier in its block or an enclosing one that assigns,
        annotates with a value, augments, defines or imports the name, or the
        target of the loop, ``with`` or ``case`` the read is in. That holds
        only while nothing can unbind the name again, so a name the class's
        own scope deletes (``del``, any target form) or names an ``except``
        handler with (Python deletes it when the handler ends) is never
        covered: wherever the ``del`` sits, on whatever pass of a loop, at
        the body's end too (a recompute too many). A handler's own name is
        covered inside it when no ``del`` removes it and no handler inside it
        names it, so that nothing within can unbind it. Those are the only
        statements that remove a name from a namespace; one removed at run
        time (``locals()``, ``vars()``) is past what the record reads, as
        everywhere.

        A comprehension never sees the class's names, so a name of the class
        that one reads past its first iterable (inlined into the class's
        table on 3.12+) reads past the class and is always counted (a
        function's local of that name, when the class is in one, is what it
        finds: a recompute too many). A binding in a block covers only that
        block, so a read after a ``try`` that binds the name in each branch
        counts, as does one after a walrus or a ``type`` statement binds it,
        a ``match`` guard's read of its own capture and a ``with`` item's
        read of an earlier item's target: a recompute too many. Its other
        reads are the table's globals already."""
        found: set[str] = set()
        for cls in ast.walk(node):
            if type(cls) is not ast.ClassDef:
                continue
            # Without its table (none is expected), every read may be the
            # module's.
            own = class_locals.get((cls.name, cls.lineno))
            deleted, handled = unbinds(cls.body)
            unbound = deleted | set(handled)
            # (statements, the names bound before them, the names bound
            # throughout them: a handler's own name inside it, when no `del`
            # removes it and no handler inside it names it, so nothing within
            # unbinds it; a sibling handler cannot run while it does, and a
            # loop entering it again binds the name again)
            blocks = [(cls.body, frozenset(), frozenset())]
            while blocks:
                body, outer, kept = blocks.pop()
                covered = (set(outer) - unbound) | kept
                for stmt in body:
                    reads, always = here_reads(stmt)
                    found.update(
                        n for n in (reads - covered) | always if own is None or n in own
                    )
                    names: dict[int, set[str]] = {}
                    if type(stmt) in (ast.Try, ast.TryStar):
                        names = {
                            id(h.body): {h.name}
                            for h in stmt.handlers
                            if h.name
                            and h.name not in deleted
                            and h.name not in unbinds(h.body)[1]
                        }
                    blocks.extend(
                        (
                            inner,
                            frozenset(covered | bound),
                            kept | names.get(id(inner), frozenset()),
                        )
                        for inner, bound in inner_blocks(stmt)
                    )
                    covered |= always_binds(stmt) - unbound
        return found

    def unbinds(body) -> tuple[set[str], dict[str, int]]:
        """``(deleted, handled)``: the names a class body's own scope can
        unbind, in any block of it: a ``del``'s targets, and how many
        ``except`` handlers name each name."""
        deleted: set[str] = set()
        handled: dict[str, int] = {}
        pending = [body]
        while pending:
            for stmt in pending.pop():
                if type(stmt) is ast.Delete:
                    deleted.update(n for t in stmt.targets for n in target_names(t))
                if type(stmt) in (ast.Try, ast.TryStar):
                    for h in stmt.handlers:
                        if h.name:
                            handled[h.name] = handled.get(h.name, 0) + 1
                pending.extend(inner for inner, _ in inner_blocks(stmt))
        return deleted, handled

    def target_names(target) -> set[str]:
        """The names an assignment target binds: a name, or those in a tuple
        or list of targets; not an attribute's or an item's."""
        if type(target) is ast.Name:
            return {target.id}
        if type(target) in (ast.Tuple, ast.List):
            return {n for e in target.elts for n in target_names(e)}
        if type(target) is ast.Starred:
            return target_names(target.value)
        return set()

    def always_binds(stmt) -> set[str]:
        """The names a class body's statement binds whenever it completes."""
        kind = type(stmt)
        if kind is ast.Assign:
            return {n for t in stmt.targets for n in target_names(t)}
        if kind is ast.AnnAssign:
            return target_names(stmt.target) if stmt.value is not None else set()
        if kind is ast.AugAssign:
            return target_names(stmt.target)
        if kind in defs:
            return {stmt.name}
        if kind is ast.Import:
            return {(a.asname or a.name).partition(".")[0] for a in stmt.names}
        if kind is ast.ImportFrom:
            return {a.asname or a.name for a in stmt.names}
        return set()

    def inner_blocks(stmt) -> list:
        """``(statements, names bound before they run)`` of the blocks a
        class body's statement holds in that same scope."""
        kind = type(stmt)
        if kind in (ast.For, ast.AsyncFor):
            return [(stmt.body, target_names(stmt.target)), (stmt.orelse, set())]
        if kind in (ast.With, ast.AsyncWith):
            bound = {
                n
                for item in stmt.items
                if item.optional_vars is not None
                for n in target_names(item.optional_vars)
            }
            return [(stmt.body, bound)]
        if kind in (ast.If, ast.While):
            return [(stmt.body, set()), (stmt.orelse, set())]
        if kind in (ast.Try, ast.TryStar):
            # A handler's name is unbound when it ends (`unbinds`); inside it,
            # `class_body_reads` keeps it bound when nothing within unbinds it.
            handlers = [(h.body, set()) for h in stmt.handlers]
            return [
                (stmt.body, set()),
                *handlers,
                (stmt.orelse, set()),
                (stmt.finalbody, set()),
            ]
        if kind is ast.Match:
            return [(case.body, captures(case.pattern)) for case in stmt.cases]
        return []

    def captures(pattern) -> set[str]:
        return {
            n
            for sub in ast.walk(pattern)
            for n in (
                getattr(sub, "name", None)
                if type(sub) in (ast.MatchAs, ast.MatchStar)
                else None,
                getattr(sub, "rest", None) if type(sub) is ast.MatchMapping else None,
            )
            if n
        }

    def here_reads(stmt) -> tuple[set[str], set[str]]:
        """``(reads, past_the_class)``: the names a class body's statement
        reads in the class's scope, but in the blocks it holds
        (``inner_blocks``): its expressions, an augmented target, a nested
        definition's decorators, defaults and annotations, a nested class's
        decorators, bases and keywords, a lambda's defaults and a
        comprehension's first iterable; and the names a comprehension in it
        reads past that, which never see the class's (``comprehension_reads``).
        Not a function's, a lambda's or a nested class's own body, whose
        reads of the module's names are the table's globals."""
        kind = type(stmt)
        names: set[str] = set()
        past: set[str] = set()
        if kind is ast.AugAssign and type(stmt.target) is ast.Name:
            names.add(stmt.target.id)
        if kind in (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef):
            roots = run_here(stmt)
            if kind is not ast.ClassDef:
                a = stmt.args
                params = [*a.posonlyargs, *a.args, *a.kwonlyargs, a.vararg, a.kwarg]
                roots += [p.annotation for p in params if p and p.annotation]
                if stmt.returns is not None:
                    roots.append(stmt.returns)
        else:
            # Its own parts: an `if`'s test, a loop's iterable, a handler's
            # type, a case's pattern and guard, not the statements in them.
            skip = {id(s) for inner, _ in inner_blocks(stmt) for s in inner}
            roots = [c for c in ast.iter_child_nodes(stmt) if id(c) not in skip]
            if kind in (ast.Try, ast.TryStar):
                roots = [h.type for h in stmt.handlers if h.type is not None]
            elif kind is ast.Match:
                roots = [stmt.subject]
                for case in stmt.cases:
                    roots.append(case.pattern)
                    if case.guard is not None:
                        roots.append(case.guard)
        comps = (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)
        stack = list(roots)
        while stack:
            sub = stack.pop()
            kind = type(sub)
            if kind is ast.Lambda:
                stack.extend(run_here(sub))
                continue
            if kind in comps:
                stack.append(sub.generators[0].iter)
                past |= comprehension_reads(sub, frozenset())
                continue
            if kind is ast.Name and type(sub.ctx) is ast.Load:
                names.add(sub.id)
            stack.extend(ast.iter_child_nodes(sub))
        return names, past

    def comprehension_reads(comp, bound: frozenset) -> set[str]:
        """The names a comprehension's own scope reads: past its first
        iterable (its element, conditions and later iterables, a nested
        comprehension's first iterable, a lambda's defaults), not those its
        targets or an enclosing comprehension's bind (``bound``)."""
        bound = bound | {n for g in comp.generators for n in target_names(g.target)}
        parts = [g.iter for g in comp.generators[1:]]
        parts += [cond for g in comp.generators for cond in g.ifs]
        if type(comp) is ast.DictComp:
            parts += [comp.key, comp.value]
        else:
            parts.append(comp.elt)
        comps = (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)
        names: set[str] = set()
        stack = list(parts)
        while stack:
            sub = stack.pop()
            kind = type(sub)
            if kind is ast.Lambda:
                stack.extend(run_here(sub))
                continue
            if kind in comps:
                stack.append(sub.generators[0].iter)
                names |= comprehension_reads(sub, bound)
                continue
            if kind is ast.Name and type(sub.ctx) is ast.Load and sub.id not in bound:
                names.add(sub.id)
            stack.extend(ast.iter_child_nodes(sub))
        return names

    def code_reads(node) -> set[str]:
        if isinstance(node, defs):
            return scope_reads.get(node.name, set()) | header_reads(node)
        if isinstance(node, type_alias):
            # A `type X[T] = ...` statement (3.12+) is all in its
            # type-parameter scope.
            return loads([node]) - {p.name for p in node.type_params}
        # Any other statement: the names it evaluates itself, and each
        # function or `type` statement in its blocks (an `if`'s, a `try`'s,
        # a `with`'s, a loop's, a `match`'s) read as a top-level one is (#323):
        # its body by the symbol table, which lists a function in a block as
        # the module's own child, so neither its parameters nor its locals
        # count, as for a top-level function. A function's own scope never
        # reads a module name it binds locally, but a class body does
        # (`lr = lr` reads the module's `lr`), and the table calls that name
        # the class's. So a class in a block, and a function in one that
        # holds a class anywhere in it, is walked as main walked it, which
        # over-counts their locals. `class_body_reads` adds what such a class
        # body reads either way (#336); reading these by the table instead
        # would subtract from main's reading, which needs its own equivalence
        # run.
        found: set[str] = set()
        stack = [node]
        while stack:
            sub = stack.pop()
            if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef)):
                # Its own scope, by its name and line: not another scope of
                # its name (`try: from _c import f / except: def f(...)`
                # beside a top-level `def f`). Without one, walked as main
                # walked it.
                body = scope_at.get((sub.name, sub.lineno))
                if body is None or any(type(n) is ast.ClassDef for n in ast.walk(sub)):
                    found |= loads([sub])
                else:
                    found |= body | header_reads(sub)
                continue
            if isinstance(sub, type_alias):
                found |= reads(sub)
                continue
            if isinstance(sub, ast.ClassDef):
                found |= loads([sub])
                continue
            if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Load):
                found.add(sub.id)
            stack.extend(ast.iter_child_nodes(sub))
        return found

    def run_here(node) -> list:
        """What a definition evaluates where it is defined, but annotations:
        decorators and defaults, or decorators, bases and keywords. A generic
        class's bases and keywords are in its type-parameter scope instead,
        but a walrus is a syntax error there, so they bind nothing here."""
        if isinstance(node, ast.ClassDef):
            return [
                *node.decorator_list,
                *node.bases,
                *(k.value for k in node.keywords),
            ]
        args = node.args
        return [
            *getattr(node, "decorator_list", ()),
            *args.defaults,
            *(d for d in args.kw_defaults if d is not None),
        ]

    def declared_global(node) -> set[str]:
        """The names a definition, or a definition nested in it (a method, an
        inner function), declares ``global`` and binds in that same scope (by
        ``scope_binds``, so a walrus, an import or a capture binds too):
        running it binds the module's name. One it only reads binds nothing.
        Each nested scope is its own: its globals are found as it is walked."""
        found: set[str] = set()
        scopes = [node]
        while scopes:
            scope = scopes.pop()
            declared: set[str] = set()
            stack = list(scope.body)
            while stack:
                n = stack.pop()
                if isinstance(n, defs):
                    scopes.append(n)
                    continue
                if isinstance(n, ast.Lambda):
                    continue
                if isinstance(n, ast.Global):
                    declared.update(n.names)
                stack.extend(ast.iter_child_nodes(n))
            if declared:  # most scopes declare none: no second walk
                stored: set[str] = set()
                for stmt in scope.body:
                    stored |= scope_binds(stmt)
                found |= declared & stored
        return found

    def binds(node) -> set[str]:
        if isinstance(node, defs):
            # Its name, as on main. A global its body sets (a function's
            # when called, a class's when defined) and a walrus in its
            # header are not counted: a `def main()` that sets a global and
            # holds the run call would otherwise count its grid.
            return {node.name}
        return scope_binds(node, nested_globals=True)

    def scope_binds(node, nested_globals: bool = False) -> set[str]:
        """The names a statement binds in the scope it is in: its targets, a
        definition's name, an import's names, a ``match`` capture, and a
        walrus in what a nested definition evaluates there (its defaults,
        decorators, annotations); not a comprehension's variables or a nested
        scope's locals. With ``nested_globals``, also the globals a
        definition nested in the statement assigns (``declared_global``)."""
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            return {
                (alias.asname or alias.name).partition(".")[0] for alias in node.names
            }
        names: set[str] = set()
        comps = (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)
        # Iterative: a long generated expression must not exhaust the stack.
        stack = [(node, False)]
        while stack:
            sub, in_comp = stack.pop()
            if isinstance(sub, defs):
                names.add(sub.name)  # a definition inside `try:` or `if:`
                if nested_globals:
                    # A global that a definition in a block (or one nested
                    # in it) assigns binds the module's name, as main's walk
                    # over the whole block saw.
                    names.update(declared_global(sub))
                # Its body binds its own names; what it evaluates here (a
                # walrus in a default or an annotation) binds the module's.
                stack.extend((e, in_comp) for e in run_here(sub))
                if not isinstance(sub, ast.ClassDef):
                    a = sub.args
                    params = [*a.posonlyargs, *a.args, *a.kwonlyargs, a.vararg, a.kwarg]
                    stack.extend(
                        (p.annotation, in_comp) for p in params if p and p.annotation
                    )
                    if sub.returns is not None:
                        stack.append((sub.returns, in_comp))
                continue
            if isinstance(sub, ast.Lambda):
                args = sub.args
                stack.extend(
                    (e, in_comp)
                    for e in (*args.defaults, *(d for d in args.kw_defaults if d))
                )
                continue
            if isinstance(sub, ast.NamedExpr):
                if isinstance(sub.target, ast.Name):
                    names.add(sub.target.id)  # the module's, from a comprehension too
                stack.append((sub.value, in_comp))
                continue
            if isinstance(sub, comps):
                in_comp = True  # its variables are its own
            elif isinstance(sub, ast.Name) and isinstance(
                sub.ctx, (ast.Store, ast.Del)
            ):
                if not in_comp:
                    names.add(sub.id)
            elif isinstance(sub, ast.AnnAssign) and sub.value is None:
                # An annotation alone binds nothing, but what it evaluates
                # can: a walrus in the annotation, or in a subscript or
                # attribute target, which runs though nothing is assigned.
                stack.append((sub.annotation, in_comp))
                if not isinstance(sub.target, ast.Name):
                    stack.append((sub.target, in_comp))
                continue
            elif isinstance(sub, (ast.Import, ast.ImportFrom)):
                names.update(scope_binds(sub))
                continue
            elif isinstance(sub, (ast.MatchAs, ast.MatchStar)) and sub.name:
                names.add(sub.name)
            elif isinstance(sub, ast.MatchMapping) and sub.rest:
                names.add(sub.rest)
            stack.extend((child, in_comp) for child in ast.iter_child_nodes(sub))
        return names

    statements = []
    in_else: set[int] = set()
    for node in tree.body:
        if _is_main_guard(node):
            # The body runs as __main__; the else runs where the script is
            # imported (a spawn child re-imports it as __mp_main__). Both
            # count, the else marked as such, so moving a statement between
            # them is an edit.
            statements += (node.body if main else []) + node.orelse
            in_else.update(id(stmt) for stmt in node.orelse)
        else:
            statements.append(node)
    candidates = [(n, binds(n)) for n in statements]
    binders: dict[str, list] = {}
    for n, names in candidates:
        for name in names:
            binders.setdefault(name, []).append(n)

    def base(node):
        while isinstance(node, (ast.Call, ast.Attribute, ast.Subscript)):
            node = node.func if isinstance(node, ast.Call) else node.value
        return node.id if isinstance(node, ast.Name) else None

    def project_import(node, name: str) -> bool:
        for alias in node.names:
            bound = (alias.asname or alias.name).partition(".")[0]
            if bound != name and alias.name != "*":
                continue
            if isinstance(node, ast.ImportFrom):
                if node.level:
                    # Relative: the script's own package (`python -m
                    # pkg.train`), so the project's.
                    return True
                if not node.module:
                    return False
                module = node.module
            else:
                module = alias.name
            return _project_file_of(module) is not None
        return False

    def decorator_registers(name: str, node, read: set[str], seen: set) -> bool:
        """Main's rule for decorator ``name``: one of its binders (or, for a
        name no statement binds, a star import) is a project import, or is
        script code reading what counted code reads. Followed through an alias
        of it too (``register_model = register``), bounded."""
        if name in seen or len(seen) > 50:
            return False
        seen.add(name)
        # A name no statement binds may come from a star import.
        star = [b for b in binders.get("*", ()) if not binders.get(name)]
        for binder in [*binders.get(name, ()), *star]:
            if isinstance(binder, (ast.Import, ast.ImportFrom)):
                if project_import(binder, name):
                    return True
            elif binder is not node and reads(binder) & read:
                return True
        for binder in binders.get(name, ()):
            if isinstance(binder, ast.Assign) and isinstance(
                binder.value, (ast.Name, ast.Attribute)
            ):
                alias = base(binder.value)
                if alias and decorator_registers(alias, node, read, seen):
                    return True
        return False

    def registers(node, read: set[str]) -> bool:
        """A decorated definition whose decorator comes from a project module,
        or is defined in the script reading what counted code reads. Not one
        whose decorator is merely read too (``@mushin.sweep`` on the task and
        on another sweep)."""
        for deco in getattr(node, "decorator_list", ()):
            name = base(deco)
            if name is not None and decorator_registers(name, node, read, set()):
                return True
        return False

    kept = [
        n
        for n, names in candidates
        if names & roots
        or "*" in names
        or (isinstance(n, ast.ImportFrom) and n.module == "__future__")
    ]
    kept_ids = {id(n) for n in kept}
    pending = [(n, names) for n, names in candidates if names and id(n) not in kept_ids]
    # What counted code reads, its hints' text included (#324), what its code
    # alone reads, for the registering-decorator rule, and the names its
    # hints name, whose aliases' strings a hint reader resolves too (#329).
    read: set[str] = set()
    read_code: set[str] = set()
    typed: set[str] = set()
    for n in kept:
        read |= full_reads(n)
        read_code |= reads(n)
        typed |= hints(n)[1]
    walked: set[tuple[int, int]] = set()  # (statement, its alias pair)
    while True:
        grew = False
        for n in kept:
            for i, (names, value, own, declared, shadow) in enumerate(pairs(n)):
                if (id(n), i) in walked or not (declared or names & typed):
                    continue
                walked.add((id(n), i))
                # Its bare names are evaluated where it stands: code reads.
                more, more_named = annotation_names(
                    type_parts(value, declared, shadow),
                    own,
                    as_text=False,
                    alias=True,
                    shadow=shadow,
                )
                if not (more <= read and more_named <= typed):
                    grew = True
                    read |= more
                    typed |= more_named
        add = [
            (n, names)
            for n, names in pending
            if names & read
            or (isinstance(n, defs) and n.decorator_list and registers(n, read_code))
        ]
        if not add and not grew:
            break
        added = {id(n) for n, _ in add}
        for n, _ in add:
            kept.append(n)
            read |= full_reads(n)
            read_code |= reads(n)
            typed |= hints(n)[1]
        pending = [(n, names) for n, names in pending if id(n) not in added]
    counted = {id(sub) for n in kept for sub in ast.walk(n)}
    kept += [n for n in _imports_for_effect(tree) if id(n) not in counted]
    kept.sort(key=lambda node: node.lineno)

    body = []
    for n in kept:
        c = copy.deepcopy(n)
        if id(n) in in_else:
            # A fixed marker, not the guard's own test: both spellings of the
            # guard are one guard.
            # A name no source can spell.
            marker = ast.Name(id="<main else>", ctx=ast.Load())
            c = ast.If(test=marker, body=[ast.Pass()], orelse=[c])
        body.append(c)
    return _strip_tree(
        ast.Module(body=body, type_ignores=[]),
        main_guards=not main,  # a script runs as __main__: its guards run too
    )


#: The digest each loaded module (or driver script) had when this process
#: first recorded that load of it, to warn when its file moves: key -> (the
#: load's identity, digest). A
#: module's identity is its ``__spec__``, which a reload replaces; a script's,
#: the root functions and classes it defined, which running it again (IPython's
#: ``%run``) makes anew.
_LOAD_BASELINE: dict = {}


def _loaded_digest(name: str, digest: str) -> str:
    """``digest``, the file as it is now, after warning (once) when module
    ``name`` is loaded and its file changed since this process first recorded
    that load of it: if it was not reloaded, the old code still runs. The file
    is recorded either way, since an in-place reload (IPython's %autoreload
    patches functions without replacing ``__spec__``) does run the new code,
    and this process cannot tell the two apart. A LazyLoader module whose
    file has not run (``_unloaded_lazy``) takes no baseline yet: none of its
    code runs, so none of it can be stale, and its first read runs the file
    as it is then."""
    import sys

    module = sys.modules.get(name)
    if module is not None and not _unloaded_lazy(module):
        identity = (getattr(module, "__spec__", None) or module,)
        _warn_if_moved(name, name, identity, digest)
    return digest


def _refs(objects) -> tuple:
    """Weak references to a load's identity objects where they allow one, so
    the baseline never keeps a script's namespace (its datasets, its models)
    alive after the user dropped it."""
    out = []
    for obj in objects:
        try:
            out.append(_weakref.ref(obj))
        except TypeError:
            out.append(lambda obj=obj: obj)
    return tuple(out)


def _warn_if_moved(key, what: str, identity: tuple, digest: str) -> None:
    """Record ``digest`` for this load (``identity``) of ``key`` the first
    time; afterwards, warn (once per load) when the digest moved within it."""
    seen = _LOAD_BASELINE.get(key)
    same = (
        seen is not None
        and len(seen[0]) == len(identity)
        and all(ref() is obj for ref, obj in zip(seen[0], identity, strict=True))
    )
    if not same:
        _LOAD_BASELINE[key] = (_refs(identity), digest, [False])
    elif seen[1] != digest and not seen[2][0]:
        seen[2][0] = True  # warned for this load; a reload warns again
        _warn_stale(what)


def _warn_stale(what: str) -> None:
    warn_best_effort(
        f"resume/cache_dir: {what} changed on disk after this process loaded it; "
        "unless it was reloaded, the old code still runs while the cells computed "
        "now are recorded as the new code's: reload it (or restart) before "
        "resuming.",
        stacklevel=3,
    )


def _namespace_modules(namespace: dict) -> list[str]:
    """For a module with no file (a notebook): the project modules its names
    refer to, by module values, by the modules their functions and classes
    come from, and by the classes of other values, inspected by type only.
    Its own code is not compared.

    On 3.15 a lazy import (PEP 810: ``lazy import m``, or any import under
    ``-X lazy_imports=all`` or a ``__lazy_modules__``) binds a proxy, and it
    stays in the namespace until a lookup of its name imports the module,
    usually when the task first runs, after this record is taken. It counts
    as the name it will import (``_file_entries`` adds the packages)."""
    import types

    names = set()
    for value in list(namespace.values()):
        kind = type(value)
        try:
            module_name = _module_name_of(value)
            if module_name is not None:
                if module_name[0] is not None:
                    names.add(module_name[0])
            elif kind is types.FunctionType or issubclass(kind, type):
                module = value.__module__
                if isinstance(module, str):
                    names.add(module)
            elif isinstance(kind.__module__, str):
                names.add(kind.__module__)  # an instance: its class's module
        except Exception:  # noqa: BLE001 - a value that resists inspection
            continue
    names.discard(namespace.get("__name__"))
    return sorted(names)


def _lazy_import_name(proxy) -> str | None:
    """The dotted name a PEP 810 lazy import will import: ``m``, or ``m.f``
    for ``lazy from m import f``, which names a module or an attribute (an
    attribute resolves to no file, and ``m``'s is recorded through it). An
    unresolved proxy refuses every attribute (AttributeError), and resolving
    it would import the module, so the name comes from the type's repr,
    ``<lazy_import 'm.f'>``. That format is
    CPython's, pinned by a test on every supported version that has lazy
    imports."""
    # Any text up to the quote: an identifier cannot hold one, and `\w` misses
    # identifier characters such as U+00B7 MIDDLE DOT and Indic vowel signs.
    match = re.fullmatch(r"<lazy_import '([^']+)'>", type(proxy).__repr__(proxy))
    return match.group(1) if match else None


# --- code defined in a notebook ----------------------------------------------
#
# A notebook has no file to compare, and its cell history is not the code in
# force (cells run out of order, fail partway, and are replayed after a
# restart). The kernel's namespace is: a function's code names the cell text
# of the version now bound, and a class is found through its methods. The
# record follows the names the roots' code looks up, through those objects,
# and compares their definitions, one entry per name. It compares no value:
# a value is only safe to compare when every writer of it is found, and in a
# notebook a writer can sit wherever a value can (four review rounds found
# them in containers, instances, bound methods and decorator closures).
# Definitions are static. See
# docs/superpowers/specs/2026-10-27-notebook-code-record-design.md.

#: The keys the driver's notebook entries, the modules the notebook code
#: names as main read them, and the modules followed after every other seed
#: (those its kept cells import, and the later readings) ship under in
#: ``script_entries``: no script path can be any of them (those end in
#: ``.py``).
NOTEBOOK_ENTRIES = "<notebook>"
NOTEBOOK_MODULES = "<notebook modules>"
NOTEBOOK_LATER_MODULES = "<notebook later modules>"

#: The key, there too, of the project modules that a driver script which
#: defines no root imports for their effect (`_driver_modules`).
DRIVER_MODULES = "<driver modules>"

#: The key, there too, of where the run's functions are defined
#: (`_root_places`).
ROOT_PLACES = "<root places>"

#: The name in a record's ``places`` of each of the run's functions, in the
#: order every caller gives them in, and of the config's ``_target_``
#: classes that the driver script defines.
ROOT_ROLES = ("task", "pre_task")
TARGET_ROLE = "_target_"

#: The name there of the list of packages that are folders without an
#: ``__init__.py`` (`_plain_folders`).
FOLDERS = "folders"

#: IPython's own names in a kernel's namespace (its input and output history
#: and helpers): they change with every cell and are never the task's code.
_IPYTHON_NAME = re.compile(
    r"_+|_i+|_i?\d+|_oh|_ih|_dh|In|Out|get_ipython|exit|quit|_exit_code"
)

#: The functions and classes one record takes.
_NOTEBOOK_MAX_OBJECTS = 2000
_CELL_TREES_MAX = 128

#: Bytecode that looks a name up in the globals, and that rebinds one.
_GLOBAL_READS = frozenset({"LOAD_GLOBAL", "LOAD_NAME", "LOAD_FROM_DICT_OR_GLOBALS"})
_GLOBAL_WRITES = frozenset({"STORE_GLOBAL", "DELETE_GLOBAL"})

_CELL_TREES: dict[str, object] = {}
_CODE_NAMES: dict = {}
#: A cell tree's scope index and its units' readings, one entry per tree
#: (the tree kept with it, so its nodes' ids stay its own), bounded like the
#: trees.
_SCOPE_INDEXES: dict = {}


def _kernel_name(name: str) -> bool:
    """A name a kernel's namespace holds that is never the task's code: a
    dunder, or one of IPython's (``_IPYTHON_NAME``)."""
    return bool(
        (name.startswith("__") and name.endswith("__")) or _IPYTHON_NAME.fullmatch(name)
    )


_NOTEBOOK_TRUNCATION_WARNED: list = []
_NOTEBOOK_ANNOTATION_WARNED: list = []
#: What ``_notebook_entries`` gives when only what the annotations reach is
#: past the object bound: ``_notebook_record`` takes it again without them.
_ANNOTATIONS_OVER = object()
_NOTEBOOK_FAILURE_WARNED: list = []
_CELL_SCAN_WARNED: list = []
_HISTORY_WARNED: list = []
#: The notebook's later modules cut by the file bound: per run in the driver
#: (``driver_script_entries`` clears it), once per process in a parallel
#: worker, as ``_TRUNCATION_WARNED`` is.
_LATER_TRUNCATION_WARNED: list = []


def _cell_entry(entry) -> bool:
    return type(entry) is tuple and len(entry) == 4 and type(entry[2]) is list


def _kept_cell(entry, legacy: bool) -> bool:
    """Whether a ``linecache`` entry is a notebook cell's text: one with no
    mtime (IPython 8.6 and later, ipykernel), or any entry of IPython 7's own
    ``linecache._ipython_cache`` (``legacy``), which wrote one."""
    return _cell_entry(entry) and (legacy or entry[1] is None)


def _cell_lines(filename) -> list | None:
    """The text of a notebook cell, as IPython keeps it in ``linecache``: an
    entry with no modification time (a file on disk has one, and can have
    changed since the code was compiled), or, before IPython 8.6, which wrote
    one, an entry in its own ``linecache._ipython_cache``."""
    import linecache

    entry = linecache.cache.get(filename)
    if _kept_cell(entry, legacy=False):
        return entry[2]
    kept = getattr(linecache, "_ipython_cache", None)
    if type(kept) is dict:
        entry = kept.get(filename)
        if _kept_cell(entry, legacy=True):
            return entry[2]
    return None


#: The characters ``str.splitlines`` ends a line at and ``compile`` does not
#: (both end one at ``\n``, ``\r`` and ``\r\n``). IPython keeps a cell as
#: ``[line + "\n" for line in text.splitlines()]``, so each of these in a
#: cell's text adds a kept line ``compile`` never counted, and is lost: the
#: kept text's line numbers are not the code's, and a cell holding one in a
#: string may not even parse as kept (``_cell_texts``). A raw string, so
#: the literal is ASCII (``re`` reads the escapes).
_SPLIT_ONLY = re.compile(r"[\v\f\x1c\x1d\x1e\x85\u2028\u2029]")
#: How many cell texts the cell watch keeps (``_keep_cell_text``).
_SPLIT_TEXTS_MAX = 1024


def _kept_form(text: str) -> str:
    """``text`` as IPython keeps a cell of it (``_SPLIT_ONLY``), without its
    trailing newlines (the shell's history strips them)."""
    return "\n".join(text.splitlines()).rstrip("\n")


def _compiled_texts() -> dict[str, list[str]]:
    """``{kept form: [text, ...]}`` for the cells whose text holds a
    ``_SPLIT_ONLY`` character: the texts ``compile`` may have seen for what
    the kernel keeps of them (``_kept_form``), without trailing newlines.
    From the shell's history (every stored cell, as IPython compiled it,
    before ``import mushin`` too) and the cell watch's (``_keep_cell_text``:
    a cell run without being stored, a magic's inner cell). A known text
    without such a character whose kept form is one of these is a candidate
    too: two cells that differ only by them keep the same lines, and which
    one a function's code came from cannot be told by them. Empty, the usual
    case, when no known text holds one: then nothing but a search per text
    runs. A history that cannot be read warns (``_warn_history_unread``),
    and the watch's texts still count."""
    shell = _shell()
    if shell is None:
        return {}
    known: list[str] = []
    try:
        manager = getattr(shell, "history_manager", None)
        history = getattr(manager, "input_hist_parsed", None)
        if type(history) is list:
            known.extend(t for t in history if type(t) is str)
    except Exception as error:  # noqa: BLE001 - the watch's texts still count
        _warn_history_unread(error)
    state = _cell_watch(register=False)
    watched = state.get("texts") if state is not None else None
    if type(watched) is dict:
        known.extend(t for t in list(watched) if type(t) is str)
    split: list[str] = []
    plain: list[str] = []
    for text in known:
        (plain if _SPLIT_ONLY.search(text) is None else split).append(text)
    if not split:
        return {}
    index: dict[str, dict[str, None]] = {}
    for text in split:
        index.setdefault(_kept_form(text), {})[text.rstrip("\n")] = None
    for text in plain:
        # Without a carriage return, a plain text's kept form is itself.
        key = text.rstrip("\n") if "\r" not in text else _kept_form(text)
        found = index.get(key)
        if found is not None:
            found[text.rstrip("\n")] = None
    return {key: list(texts) for key, texts in index.items()}


def _cell_texts(lines, compiled: dict | None) -> list[str]:
    """The texts ``compile`` may have seen for a cell the kernel keeps as
    ``lines``: those ``compiled`` (``_compiled_texts``) has for its kept form,
    else the kept text itself, whose line numbers are the code's when it
    held no ``_SPLIT_ONLY`` character (it may have held one that neither the
    history nor the cell watch saw). More than one: which cannot be told."""
    text = "".join(lines)
    found = compiled.get(_kept_form(text)) if compiled else None
    return list(found) if found else [text]


def _parse_cell(text: str):
    """A cell's syntax tree, or None when it does not parse. Its warnings (an
    invalid escape sequence's ``SyntaxWarning``) are not shown again: the
    kernel showed them when the cell ran. (Changing the filters resets
    Python's once-per-place memory; this module's own warnings keep their
    own.)"""
    import ast
    import warnings

    # A cell may await at the top level (ipykernel compiles it so).
    flags = ast.PyCF_ONLY_AST | ast.PyCF_ALLOW_TOP_LEVEL_AWAIT
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return compile(text, "<cell>", "exec", flags)
    except (SyntaxError, ValueError, RecursionError, MemoryError, OverflowError):
        # (3.11's parser raises MemoryError past its depth guard.) The kernel
        # could not compile such a cell either, so it never ran.
        return None


def _cell_tree(lines):
    """A cell's syntax tree without docstrings, from its ``lines`` joined (a
    text can be passed as one item), cached by its text (a few, since a long
    session runs many cells); None when it does not parse."""
    text = "".join(lines)
    key = _short_hash(text.encode("utf-8", "surrogatepass"))
    if key in _CELL_TREES:
        return _CELL_TREES[key]
    tree = _parse_cell(text)
    if tree is not None:
        try:
            tree = _strip_tree(tree, main_guards=False)
        except (ValueError, RecursionError):  # a tree too deep to walk
            tree = None
    while len(_CELL_TREES) >= _CELL_TREES_MAX:
        evicted = _CELL_TREES.pop(next(iter(_CELL_TREES)))
        _SCOPE_INDEXES.pop(id(evicted), None)  # its scope index goes with it
    _CELL_TREES[key] = tree
    return tree


#: What each kept cell imports, by its text: names only, no trees, so a
#: session keeping many cells parses each once. It holds the cells the last
#: scan saw, so it is bounded by what ``linecache`` keeps.
_CELL_IMPORTS: dict[str, tuple] = {}


def _first_line(node) -> int:
    """A ``class`` statement's first line: its first decorator's, or its own
    (as the compiler's ``__firstlineno__`` and a body function's first line
    count it)."""
    return min([node.lineno, *(d.lineno for d in node.decorator_list)])


def _class_nodes(tree) -> list:
    """``(node, qualname, path, top)`` for each ``class`` statement in a cell's
    tree: its qualname as the compiler makes it (``A.C`` in a class,
    ``f.<locals>.C`` in a function, the bare name when the enclosing function
    or class declares it ``global``); its path from the cell's top, one
    ``(parent type, field, index)`` per step (``_exclusive``); and
    whether it is one of the cell's own statements, outside any function's
    or class's body (``top``)."""
    import ast

    defs = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)

    def declared_global(node) -> frozenset:
        names: set[str] = set()
        stack = list(node.body)
        while stack:
            sub = stack.pop()
            if type(sub) is ast.Global:
                names.update(sub.names)
            elif type(sub) not in defs and type(sub) is not ast.Lambda:
                stack.extend(ast.iter_child_nodes(sub))
        return frozenset(names)

    def children(node, prefix, globs, path, top) -> list:
        out = []
        kind = type(node).__name__
        for field, value in ast.iter_fields(node):
            items = value if type(value) is list else [value]
            for index, child in enumerate(items):
                if isinstance(child, ast.AST):
                    step = (kind, field, index)
                    out.append((child, prefix, globs, (*path, step), top))
        return out

    found: list = []
    stack = children(tree, "", frozenset(), (), True)
    while stack:
        node, prefix, globs, path, top = stack.pop()
        kind = type(node)
        if kind in defs:
            qualname = node.name if node.name in globs else prefix + node.name
            if kind is ast.ClassDef:
                found.append((node, qualname, path, top))
                inner = qualname + "."
            else:
                inner = qualname + ".<locals>."
            inside = declared_global(node)
            for i, child in enumerate(node.body):
                step = (kind.__name__, "body", i)
                stack.append((child, inner, inside, (*path, step), False))
        elif kind is not ast.Lambda:
            stack.extend(children(node, prefix, globs, path, top))
    return found


def _exclusive(one: tuple, other: tuple) -> bool:
    """Whether two statements' paths (``_class_nodes``) part where only one of
    them can run: an ``if``'s body against its ``orelse`` (an ``elif`` chain
    is nested ``orelse``s), or two cases of a ``match``. Any other parting
    (one block, a ``try``'s body and a handler, a statement after an ``if``)
    can run both. Both paths start at one root, so at their first different
    step they leave the same parent."""
    for a, b in zip(one, other, strict=False):
        if a == b:
            continue
        if a[0] == "If":
            return a[1] != b[1]
        if a[0] == "Match":
            return a[1] == b[1] == "cases" and a[2] != b[2]
        return False
    return False


def _cell_imports(
    text: str,
) -> tuple[tuple[str, ...], tuple[tuple[str, str, bool], ...], tuple[str, ...]]:
    """``(modules, bindings, classes)`` for a cell's text. ``classes``: the
    qualnames of its ``class`` statements (``_class_nodes``). ``modules``:
    what its absolute imports name, at any depth (``_import_pairs``).
    ``bindings``:
    ``(name, dotted, lazy)`` for each import among the cell's own statements
    (not a function's or a class's, whose names are local) that binds
    ``name`` to a dotted module starting with it (``import pkg.sub`` binds
    ``pkg``, and so do ``import pkg.sub as pkg`` and ``from pkg import pkg``),
    ``lazy`` when it is written ``lazy import`` (3.15): such a statement's
    proxy reads two ways (``_chain_bases``). A cell with neither the word
    ``import`` nor a line starting with ``class`` (``_CLASS_LINE``) is not
    parsed, and one that does not parse imports and defines nothing (it never
    ran)."""
    import ast

    wanted = "import" in text or _CLASS_LINE.search(text) is not None
    tree = _parse_cell(text) if wanted else None
    if tree is None:
        return (), (), ()
    classes = tuple(sorted({qualname for _, qualname, _, _ in _class_nodes(tree)}))
    modules = tuple(sorted({n for n, level in _import_pairs(tree) if level == 0}))
    scopes = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)
    found: set[tuple[str, str, bool]] = set()
    stack = list(ast.iter_child_nodes(tree))
    while stack:
        node = stack.pop()
        kind = type(node)
        if kind in scopes:
            continue
        stack.extend(ast.iter_child_nodes(node))
        if kind is ast.Import:
            pairs = [(a.asname or a.name.partition(".")[0], a.name) for a in node.names]
        elif kind is ast.ImportFrom and node.level == 0 and node.module:
            pairs = [
                (a.asname or a.name, f"{node.module}.{a.name}")
                for a in node.names
                if a.name != "*"
            ]
        else:
            continue
        lazy = bool(getattr(node, "is_lazy", 0))
        found.update(
            (name, dotted, lazy)
            for name, dotted in pairs
            if dotted != name and dotted.partition(".")[0] == name
        )
    return modules, tuple(sorted(found)), classes


def _scan_kept_cells(compiled: dict | None = None) -> list[tuple[str, tuple]]:
    """``(text, (modules, bindings, classes))`` for every cell the kernel
    keeps: a ``linecache`` entry ``_cell_lines`` would serve (``_kept_cell``),
    read as ``compile`` saw it (``_cell_texts``, each text it may have been,
    with ``compiled`` from ``_compiled_texts``), with what ``_cell_imports``
    reads in it, cached by the text. A kept text read otherwise counts for
    its imports too, not its classes: it may be the text that ran (a cell
    neither the history nor the watch holds), and the imports are never
    fewer than reading only kept texts gives; its line numbers may not be
    the code's, so its class statements are not read. The cache keeps what
    this scan saw: a fixed bound would evict cells the next scan needs again,
    and re-parse every one once a session passes it."""
    import linecache

    sources = [linecache.cache]
    legacy = getattr(linecache, "_ipython_cache", None)
    if type(legacy) is dict:
        sources.append(legacy)
    # Each text, and whether its class statements are read.
    texts: dict[str, bool] = {}
    for source in sources:
        for entry in list(source.values()):
            if _kept_cell(entry, legacy=source is legacy):
                try:
                    kept = "".join(entry[2])
                    for text in _cell_texts(entry[2], compiled):
                        texts[text] = True
                except TypeError:  # a line that is not text
                    continue
                texts.setdefault(kept, False)
    out: list[tuple[str, tuple]] = []
    seen: dict[str, tuple] = {}
    for text, classes in texts.items():
        key = _short_hash(text.encode("utf-8", "surrogatepass"))
        found = _CELL_IMPORTS.get(key)
        if found is None:
            found = _cell_imports(text)
        seen[key] = found
        out.append((text, found if classes else (*found[:2], ())))
    _CELL_IMPORTS.clear()
    _CELL_IMPORTS.update(seen)
    return out


def _kept_cell_reading(scan) -> tuple[set[str], dict[str, set[tuple[str, bool]]]]:
    """What every cell the kernel keeps imports (``scan``, a
    ``_scan_kept_cells`` result):
    ``(modules, bindings)``, ``bindings`` mapping a name to ``(dotted,
    lazy)`` for each import binding it to a dotted module starting with it.
    Every kept cell counts, an older version of a re-run cell too: a
    submodule's code runs only if something imported it, and a cell's import
    is there however the task then reaches the module (an argument, a call's
    result, a local name the syntax cannot follow)."""
    modules: set[str] = set()
    bindings: dict[str, set[tuple[str, bool]]] = {}
    for _, found in scan:
        modules.update(found[0])
        for name, dotted, lazy in found[1]:
            bindings.setdefault(name, set()).add((dotted, lazy))
    return modules, bindings


def _kept_class_index(scan) -> dict[str, list[str]]:
    """``{qualname: [text, ...]}`` for the ``class`` statements in the cells
    the kernel keeps (a ``_scan_kept_cells`` result), each text once per
    qualname."""
    index: dict[str, list[str]] = {}
    for text, found in scan:
        for qualname in found[2]:
            index.setdefault(qualname, []).append(text)
    return index


def _lazy_bindings(bindings: dict, namespace: dict) -> dict[str, set[str]]:
    """Of the kept cells' ``bindings`` (``_kept_cell_reading``), the dotted
    modules a statement binding each name may have bound a lazy proxy for,
    in ``namespace``: one written ``lazy import``, or any once lazy imports are
    on for every import (``-X lazy_imports=all``) or for some of the
    namespace's (``__lazy_modules__``). Empty before 3.15, and when lazy
    imports are off."""
    import sys

    get_mode = getattr(sys, "get_lazy_imports", None)
    if _LAZY_IMPORT_TYPE is None or get_mode is None:
        return {}
    mode = get_mode()
    if mode == "none":
        return {}
    every = mode == "all" or "__lazy_modules__" in namespace
    out: dict[str, set[str]] = {}
    for name, pairs in bindings.items():
        lazy = {dotted for dotted, written in pairs if written or every}
        if lazy:
            out[name] = lazy
    return out


def _code_names(code) -> tuple[frozenset, frozenset]:
    """``(reads, writes)`` of a code object and the code nested in it: the
    global names it looks up and those it rebinds. From bytecode, not
    ``co_names``, which also lists attribute names (``cfg.lr`` would follow a
    global ``lr``). Bytecode only chooses what to follow; it is never hashed,
    since records are compared across Python versions."""
    import dis
    import types

    hit = _CODE_NAMES.get(code)
    if hit is not None:
        return hit
    reads: set[str] = set()
    writes: set[str] = set()
    stack = [code]
    while stack:
        current = stack.pop()
        for ins in dis.get_instructions(current):
            if type(ins.argval) is not str:
                continue
            if ins.opname in _GLOBAL_READS:
                reads.add(ins.argval)
            elif ins.opname in _GLOBAL_WRITES:
                writes.add(ins.argval)
        stack.extend(k for k in current.co_consts if type(k) is types.CodeType)
    result = (frozenset(reads), frozenset(writes))
    _cache_put(_CODE_NAMES, code, result)
    return result


def _outer_parts(node) -> list:
    """What a definition evaluates where it stands, in the enclosing scope:
    a function's decorators, defaults and annotations, a lambda's defaults,
    a class's decorators, bases and keywords, and the bounds and defaults of
    either's type parameters (3.12+, ``def f[T: pkg.sub.Base]``)."""
    import ast

    typed = [
        part
        for param in getattr(node, "type_params", ())
        for part in (
            getattr(param, "bound", None),
            getattr(param, "default_value", None),
        )
        if part is not None
    ]
    if type(node) is ast.ClassDef:
        keywords = [k.value for k in node.keywords]
        return [*node.decorator_list, *node.bases, *keywords, *typed]
    args = node.args
    parts = [*args.defaults, *(d for d in args.kw_defaults if d is not None)]
    if type(node) is ast.Lambda:
        return parts
    params = [*args.posonlyargs, *args.args, *args.kwonlyargs, args.vararg, args.kwarg]
    parts += [p.annotation for p in params if p is not None and p.annotation]
    returns = [node.returns] if node.returns else []
    return [*node.decorator_list, *parts, *returns, *typed]


def _annotation_names(nodes) -> set[str]:
    """The names the annotations in definitions ``nodes`` (a ``def`` or a
    ``class`` statement and what it holds) read, as a reader of their hints
    resolves them (``typing.get_type_hints``, pydantic, hydra-zen's
    ``builds(..., populate_full_signature=True)``): a parameter's and a
    return's, of every function in them; a class body's (a field's, a
    ``dataclass``'s); a type parameter's bound, constraints and default; in a
    string too (``x: "Helper"``, ``list["Helper"]``), read as Python reads
    one, up to eight strings deep. Not a function body's own annotation of a
    variable, which Python never evaluates. Names only: what they hold is
    the caller's to judge."""
    import ast
    import warnings

    defs = (ast.FunctionDef, ast.AsyncFunctionDef)
    exprs: list = []
    # (node, whether it sits in a function's body, where an annotation of a
    # variable is not evaluated)
    stack = [(node, False) for node in nodes]
    while stack:
        node, local = stack.pop()
        kind = type(node)
        for param in getattr(node, "type_params", ()):
            exprs += [
                part
                for part in (
                    getattr(param, "bound", None),
                    getattr(param, "default_value", None),
                )
                if part is not None
            ]
        if kind in defs:
            args = node.args
            params = [
                *args.posonlyargs,
                *args.args,
                *args.kwonlyargs,
                args.vararg,
                args.kwarg,
            ]
            exprs += [p.annotation for p in params if p is not None and p.annotation]
            if node.returns is not None:
                exprs.append(node.returns)
            # Only a statement holds an annotation (a lambda's parameters
            # have none), so an expression around the definition (a
            # decorator, a default, a base) holds none either.
            stack.extend((part, True) for part in node.body)
            continue
        if kind is ast.ClassDef:
            stack.extend((part, False) for part in node.body)
            continue
        if kind is ast.AnnAssign and not local:
            exprs.append(node.annotation)
        # The blocks a statement holds (an `if`'s, a `try`'s handlers, a
        # `match`'s cases); an expression holds no statement.
        stack.extend(
            (child, local)
            for child in ast.iter_child_nodes(node)
            if isinstance(child, (ast.stmt, ast.excepthandler, ast.match_case))
        )
    names: set[str] = set()
    pending = [(expr, 0) for expr in exprs]  # (expression, strings around it)
    while pending:
        expr, depth = pending.pop()
        for node in ast.walk(expr):
            if type(node) is ast.Name:
                names.add(node.id)
            elif type(node) is ast.Constant and type(node.value) is str:
                if depth >= 8:
                    continue
                # As the driver script's record reads a string (see
                # `_script_digest`), `'*Ts'` as `ForwardRef` does: `(*Ts,)`.
                source = node.value.strip()
                if source.startswith("*"):
                    source = f"({source},)"
                try:
                    with warnings.catch_warnings():
                        # Only its names matter: an escape in a literal inside
                        # it (`'\d'`) would warn, from no file.
                        warnings.simplefilter("ignore")
                        tree = ast.parse(source, mode="eval")
                except (
                    SyntaxError,
                    ValueError,
                    RecursionError,
                    MemoryError,  # the parser past its depth guard
                    OverflowError,
                ):
                    continue  # not Python: it names nothing
                pending.append((tree.body, depth + 1))
    return names


class _Scope:
    """A scope of a cell's syntax tree: the module's, a function's or a
    lambda's, a class body, or a comprehension's."""

    __slots__ = (
        "kind", "node", "own", "bound", "globals", "nonlocals", "declared",
        "rebinds", "visible",
    )  # fmt: skip

    def __init__(self, kind: str, node, visible: tuple):
        self.kind = kind  # "module", "function", "class" or "comp"
        self.node = node  # what opens it (the tree, for the module)
        self.own: list = []  # its nodes; a nested scope's body is not
        self.bound: dict[str, set] = {}  # name -> its targets
        self.globals: set[str] = set()
        self.nonlocals: set[str] = set()
        # The modules an import binds to a name declared `global` or
        # `nonlocal` here: they count where the declaration sends the name.
        self.declared: dict[str, set] = {}
        # ``(name, "global" or "nonlocal", targets)`` for each import or alias
        # that rebinds such a name here (``_index_entry`` registers them on
        # the binding they rebind).
        self.rebinds: list = []
        # The function scopes around it whose names it sees, outermost first
        # (a class body's are seen by neither its methods nor its
        # comprehensions).
        self.visible = visible


def _name_chain(node) -> tuple[str, ...] | None:
    """``("pkg", "sub")`` for the expression ``pkg.sub``, ``("pkg",)`` for
    ``pkg``; None for anything else."""
    import ast

    parts = []
    while type(node) is ast.Attribute:
        parts.append(node.attr)
        node = node.value
    if type(node) is not ast.Name:
        return None
    return (node.id, *reversed(parts))


def _resolve_chain(scope: _Scope, chain: tuple[str, ...]) -> set:
    """The targets of ``chain`` read in ``scope``, as Python resolves its first
    name: the innermost scope that binds it decides (``nonlocal`` skips the
    scope itself; ``global`` makes it the namespace's). A target is
    ``("module", path)``, ``("global", chain)`` (the namespace's, resolved
    when the record is taken) or ``("cell", scope id, chain)`` (a name bound to
    something unknown, in that scope)."""
    name, rest = chain[0], chain[1:]

    def extended(targets) -> set:
        out = set()
        for target in targets:
            if target[0] == "cell":
                out.add(("cell", target[1], target[2] + rest))
            else:
                out.add((target[0], target[1] + rest))
        return out

    # `global pkg; import pkg` binds the namespace's `pkg`: its module counts.
    extra: set = set()
    for current in (scope, *reversed(scope.visible)):
        if name in current.globals:
            extra |= extended(current.declared.get(name, ()))
            break
        if name in current.nonlocals:
            extra |= extended(current.declared.get(name, ()))
            continue
        hit = current.bound.get(name)
        if hit is not None:
            out = extended(hit) | extra
            if current.kind == "class":
                # A class body reads a name it binds with LOAD_NAME, which
                # falls back to the globals before the binding has run.
                out.add(("global", chain))
            return out
    return {("global", chain)} | extra


#: The most targets one name keeps; past it the name is unknown (as on main,
#: which read every local as unknown), so a long rebind chain stays cheap.
_TARGETS_MAX = 64


def _scope_bindings(scope: _Scope, standing: _Scope | None) -> None:
    """Fill ``scope.bound``: every name Python makes local to it, minus its
    ``global`` and ``nonlocal`` names.

    - An import binds a module.
    - An alias (``m = pkg``, ``s = pkg.sub``, a parameter defaulting to
      ``pkg``, read where the definition stands) binds what its value
      resolves to, and outside a class body its own cell too (a function
      made inside reads it through its closure).
    - Anything the syntax cannot tell (a parameter a caller passes, a plain
      assignment, a loop, ``with``, ``except`` or ``match`` name) binds its
      cell and the namespace's module of that name. A missed edit is the
      cost of guessing wrong the other way; a recompute is this one's.
    - A nested ``def`` or ``class`` name, and a relative import, bind only
      their cell: whatever it holds, it is not the namespace's module.
    - An import of a name declared ``global`` or ``nonlocal`` here adds its
      module to ``scope.declared`` (read in this scope); it and an alias of
      such a name are also ``scope.rebinds``, which ``_index_entry`` puts on
      the binding the declaration sends the name to.

    Aliases resolve once each, in dependency order. One in a cycle (``x =
    x.a``, ``a = x.l; x = a.r``) binds as unknown, and a name past
    ``_TARGETS_MAX`` targets becomes unknown, so the cost stays linear. The
    module's names are the namespace's, so it binds none."""
    import ast

    if scope.kind == "module":
        return
    for node in scope.own:
        if type(node) is ast.Global:
            scope.globals.update(node.names)
        elif type(node) is ast.Nonlocal:
            scope.nonlocals.update(node.names)
    skip = scope.globals | scope.nonlocals
    sid = id(scope)

    def bind(name: str, *targets) -> None:
        if name not in skip:
            scope.bound.setdefault(name, set()).update(targets)

    def cell(name: str) -> tuple:
        return ("cell", sid, (name,))

    def unknown(name: str) -> None:
        bind(name, cell(name), ("global", (name,)))

    def declaration(name: str) -> str:
        return "global" if name in scope.globals else "nonlocal"

    def imported(name: str, target) -> None:
        # Its cell too: a function made inside asks its closure, as on main.
        if name in skip:
            scope.declared.setdefault(name, set()).add(target)
            scope.rebinds.append((name, declaration(name), {target}))
        else:
            bind(name, target, cell(name))

    aliases: list = []  # (name, chain), read in this scope
    if scope.kind == "function":
        args = scope.node.args
        positional = [*args.posonlyargs, *args.args]
        defaults = dict(
            zip(
                [a.arg for a in positional[len(positional) - len(args.defaults) :]],
                args.defaults,
                strict=True,
            )
        )
        for arg, default in zip(args.kwonlyargs, args.kw_defaults, strict=True):
            if default is not None:
                defaults[arg.arg] = default
        for arg in (*positional, *args.kwonlyargs, args.vararg, args.kwarg):
            if arg is None:
                continue
            unknown(arg.arg)  # a caller can pass anything
            chain = _name_chain(defaults.get(arg.arg))
            if chain is not None:
                # Read where the definition stands, whose names are final.
                bind(arg.arg, *_resolve_chain(standing, chain))
    alias_names: set[int] = set()
    for node in scope.own:
        kind = type(node)
        if kind is ast.Assign or kind is ast.AnnAssign or kind is ast.NamedExpr:
            chain = _name_chain(node.value) if node.value is not None else None
            targets = node.targets if kind is ast.Assign else [node.target]
            for target in targets:
                if chain is not None and type(target) is ast.Name:
                    aliases.append((target.id, chain))
                    alias_names.add(id(target))
    for node in scope.own:
        kind = type(node)
        if kind is ast.Name:
            if type(node.ctx) is not ast.Load and id(node) not in alias_names:
                unknown(node.id)
        elif kind is ast.Import:
            for alias in node.names:
                # `import a.b` binds `a`; `import a.b as c` binds `a.b`.
                top = alias.name.partition(".")[0]
                path = tuple(alias.name.split(".")) if alias.asname else (top,)
                imported(alias.asname or top, ("module", path))
        elif kind is ast.ImportFrom:
            for alias in node.names:
                name = alias.asname or alias.name
                if node.level == 0 and node.module:
                    path = (*node.module.split("."), alias.name)
                    imported(name, ("module", path))
                else:
                    bind(name, cell(name))  # relative: the closure can tell
        elif kind in (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef):
            bind(node.name, cell(node.name))
        elif kind is ast.ExceptHandler and node.name:
            unknown(node.name)
        elif kind.__name__ in ("MatchAs", "MatchStar") and node.name:
            unknown(node.name)
        elif kind.__name__ == "MatchMapping" and node.rest:
            unknown(node.rest)
    named = {name for name, _ in aliases if name not in skip}
    for name in named:
        scope.bound.setdefault(name, set())
        if scope.kind != "class":
            bind(name, cell(name))
    # What each name holds before aliases add to it (an import, a default):
    # the cap keeps these, so it never drops a module main recorded.
    seeds = {name: set(scope.bound[name]) for name in named}
    # Each alias depends on the alias its value starts from; resolve them
    # dependencies first, and a cycle as unknown.
    depends = {name: set() for name in named}
    for name, chain in aliases:
        if name in named and chain[0] in named:
            depends[name].add(chain[0])
    comp_of = _components({name: sorted(deps) for name, deps in depends.items()})
    sizes: dict[int, int] = {}
    for comp in comp_of.values():
        sizes[comp] = sizes.get(comp, 0) + 1
    for name, chain in sorted(
        (a for a in aliases if a[0] in named), key=lambda a: comp_of[a[0]]
    ):
        if sizes[comp_of[name]] > 1 or name in depends[name]:
            unknown(name)
        else:
            resolved = _resolve_chain(scope, chain)
            bind(name, *resolved)
            if any(target[0] != "module" for target in resolved):
                # From something unknown, or from a global another function
                # may set before this runs: also as main read the name.
                unknown(name)
        if len(scope.bound[name]) > _TARGETS_MAX:
            scope.bound[name] = seeds[name] | {cell(name), ("global", (name,))}
    # An alias of a name declared `global` or `nonlocal` here (`nonlocal s;
    # s = pkg.other`) rebinds it where the declaration sends it. Resolved
    # here, in the scope it runs in; `_index_entry` registers it on that
    # binding, apart from `bound` and `declared`, so it never feeds another
    # resolution (`s = s.a` repeated cannot compound).
    for name, chain in aliases:
        if name in skip:
            scope.rebinds.append(
                (name, declaration(name), _resolve_chain(scope, chain))
            )


def _index_entry(tree) -> tuple:
    """``(tree, (scopes, opens, standing, rebound), readings)`` for a cell
    tree, built once. ``scopes`` is every scope, the module's first and each
    before the scopes in it; ``opens`` maps each definition or comprehension
    node (by id) to the scope it opens; ``standing`` maps each scope (by id)
    to the scope it stands in; ``rebound`` maps ``(scope id, name)`` to what
    the functions in the tree rebind that binding to (``nonlocal`` or
    ``global``); ``readings`` holds the units' readings
    (``_unit_reading``). Syntax only: nothing from a unit, a closure or the
    namespace is in it (a name bound to the namespace's value is a
    ``("global", ...)`` target, resolved later), so it is cached per tree,
    with the tree kept so its nodes' ids stay its own, and evicted with it."""
    import ast

    hit = _SCOPE_INDEXES.get(id(tree))
    if hit is not None and hit[0] is tree:
        return hit
    defs = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)
    comps = (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)
    module = _Scope("module", tree, ())
    scopes = [module]
    opens: dict[int, _Scope] = {}
    standing: dict[int, _Scope] = {id(module): None}
    roots = list(tree.body) if type(tree) is ast.Module else [tree]
    pending = [(module, roots)]
    while pending:
        scope, nodes = pending.pop()
        stack = list(nodes)
        while stack:
            node = stack.pop()
            kind = type(node)
            if kind in defs:
                # Its decorators, defaults, annotations and bases are
                # evaluated here; its body is a scope of its own.
                stack.extend(_outer_parts(node))
                if kind is not ast.Lambda:
                    scope.own.append(node)  # it binds its name here
                body = [node.body] if kind is ast.Lambda else list(node.body)
                child_kind = "class" if kind is ast.ClassDef else "function"
            elif kind in comps:
                # The first iterable is evaluated here; the rest in its own
                # scope.
                first, *later = node.generators
                stack.append(first.iter)
                body = [first.target, *first.ifs]
                for gen in later:
                    body += [gen.target, gen.iter, *gen.ifs]
                body += [node.key, node.value] if kind is ast.DictComp else [node.elt]
                child_kind = "comp"
            else:
                scope.own.append(node)
                stack.extend(ast.iter_child_nodes(node))
                continue
            sees = scope.visible
            if scope.kind in ("function", "comp"):
                sees = (*sees, scope)
            child = _Scope(child_kind, node, sees)
            opens[id(node)] = child
            standing[id(child)] = scope
            scopes.append(child)
            pending.append((child, body))
    for scope in scopes:  # each after the scope it stands in
        _scope_bindings(scope, standing[id(scope)])
    # A rebinding is the binding's too: `nonlocal s; s = pkg.pkg` in one
    # function changes what every function reading that `s` sees, a sibling's
    # included, so its targets go on the nearest enclosing function that binds
    # the name (the module's, for `global`). Capped per binding.
    rebound: dict[tuple[int, str], set] = {}
    for scope in scopes:
        for name, declared_as, targets in scope.rebinds:
            owner = module if declared_as == "global" else None
            for outer in () if owner is not None else reversed(scope.visible):
                if outer.kind != "function" or name in outer.nonlocals:
                    continue  # a comprehension is no target; this one passes it on
                if name in outer.bound:
                    owner = outer
                    break
            if owner is None:
                continue
            held = rebound.setdefault((id(owner), name), set())
            if len(held | targets) <= _TARGETS_MAX:
                held |= targets
    entry = (tree, (scopes, opens, standing, rebound), {})
    while len(_SCOPE_INDEXES) >= _CELL_TREES_MAX:
        _SCOPE_INDEXES.pop(next(iter(_SCOPE_INDEXES)))
    _SCOPE_INDEXES[id(tree)] = entry
    return entry


def _floor_reading(nodes) -> tuple[set[str], set[tuple[str, ...]]]:
    """The reading main took before #293, kept as the floor: whatever it names
    counts too, so the scope-aware reading (``_unit_reading``) only adds to
    what main recorded and never misses what it caught.

    It is main's reading, its blind spots included: a chain on a generic
    definition's own type parameter (``P.args`` in ``def f[**P](*a:
    P.args)``) is resolved against the enclosing names, a module too many at
    worst, never one too few (#323).

    ``(modules, chains)`` that definitions' syntax trees name: the modules
    their absolute imports name (as ``_import_pairs`` reads them) and each
    maximal attribute chain on a name, scope by scope with imports as the
    only bindings; a chain on a name an import binds is a module through each
    binding, a relative import's name names none, and the rest are for the
    caller to resolve (the closure first, then the namespace)."""
    import ast

    defs = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
    modules: set[str] = set()
    chains: set[tuple[str, ...]] = set()
    # (the nodes evaluated in a scope, the bindings of the functions that
    # enclose it, whether it is a class body)
    pending: list = [(list(nodes), (), False)]
    while pending:
        roots, enclosing, is_class = pending.pop()
        here: list = []
        inner_scopes: list = []
        stack = list(roots)
        while stack:
            node = stack.pop()
            kind = type(node)
            if kind in defs or kind is ast.Lambda:
                stack.extend(_outer_parts(node))
                body = [node.body] if kind is ast.Lambda else node.body
                inner_scopes.append((body, kind is ast.ClassDef))
                continue
            here.append(node)
            stack.extend(ast.iter_child_nodes(node))
        bound: dict[str, set[str]] = {}  # "" for a relative import's name
        inner = {id(n.value) for n in here if type(n) is ast.Attribute}
        found: list[tuple[str, ...]] = []
        for node in here:
            kind = type(node)
            if kind is ast.Import or kind is ast.ImportFrom:
                modules.update(n for n, level in _import_pairs(node) if level == 0)
                for alias in node.names:
                    if kind is ast.Import:
                        # `import a.b` binds `a`; `import a.b as c` binds `a.b`.
                        name = alias.asname or alias.name.partition(".")[0]
                        target = alias.name if alias.asname else name
                    else:
                        name = alias.asname or alias.name
                        absolute = node.level == 0 and node.module
                        target = f"{node.module}.{alias.name}" if absolute else ""
                    bound.setdefault(name, set()).add(target)
            elif kind is ast.Attribute and id(node) not in inner:
                parts = []
                current = node
                while type(current) is ast.Attribute:
                    parts.append(current.attr)
                    current = current.value
                if type(current) is ast.Name:
                    found.append((current.id, *reversed(parts)))
        for chain in found:
            targets = bound.get(chain[0])
            for scope in reversed(enclosing):
                if targets is not None:
                    break
                targets = scope.get(chain[0])
            if targets is None:
                chains.add(chain)
            else:
                modules.update(".".join((t, *chain[1:])) for t in targets if t)
        # A function's bindings reach the functions in it; a class body's do
        # not.
        visible = enclosing if is_class else (*enclosing, bound)
        for body, body_is_class in inner_scopes:
            pending.append((body, visible, body_is_class))
    return modules, chains


def _standing_nodes(root) -> list:
    """The nodes of a definition's outer parts, which run where it stands,
    as ``_index_entry`` puts them in that scope: a definition or
    comprehension among them adds its own outer parts (or first iterable),
    not its body."""
    import ast

    defs = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)
    comps = (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)
    out: list = []
    stack = list(_outer_parts(root))
    while stack:
        node = stack.pop()
        kind = type(node)
        if kind in defs:
            stack.extend(_outer_parts(node))
        elif kind in comps:
            stack.append(node.generators[0].iter)
        else:
            out.append(node)
            stack.extend(ast.iter_child_nodes(node))
    return out


def _unit_reading(tree, roots) -> tuple[frozenset, frozenset, frozenset, frozenset]:
    """``(modules, global chains, cell chains, rebound)`` that a unit's definitions
    (``roots``, nodes of ``tree``) name: the modules their absolute imports
    name (as ``_import_pairs`` reads them) and the attribute chains they read
    (``pkg.sub.f``) through a binding to a module; the chains on a name the
    namespace binds (``("pkg", "sub", "f")``), for the caller to resolve; and
    the chains on a name a function around the unit binds to something
    unknown, which the unit's closure holds. A chain on a name the unit binds
    to something unknown (a parameter, a loop variable) reads the
    namespace's module of that name (``_scope_bindings``). The definitions'
    outer parts are read where they stand. ``rebound`` holds what a chain
    reaches through a binding some function in the tree rebinds
    (``nonlocal``/``global``, see ``_index_entry``), as ``("module", path)``
    or ``("global", chain)`` targets, apart: main's reading did not have
    them. Each unit is read alone, so what one names does not depend on which
    were read before it; the reading is cached per (tree, definitions)."""
    import ast

    _, (scopes, opens, standing, rebinds), readings = _index_entry(tree)
    key = tuple(id(root) for root in roots)
    if key in readings:
        return readings[key]
    within = [id(n) for root in roots for n in ast.walk(root)]
    inside = [opens[i] for i in within if i in opens]
    if scopes[0].node in roots:  # the whole module (a test reads one so)
        inside.append(scopes[0])
    inside_ids = {id(scope) for scope in inside}
    reads = [(scope, scope.own) for scope in inside]
    for root in roots:
        if id(root) in opens:  # its outer parts, where it stands
            reads.append((standing[id(opens[id(root)])], _standing_nodes(root)))
    modules: set[str] = set()
    global_chains: set[tuple[str, ...]] = set()
    cell_chains: set[tuple[str, ...]] = set()
    rebound: set[tuple] = set()
    module_id = id(scopes[0])
    for scope, nodes in reads:
        inner = {id(n.value) for n in nodes if type(n) is ast.Attribute}
        for node in nodes:
            kind = type(node)
            if kind is ast.Import or kind is ast.ImportFrom:
                modules.update(n for n, level in _import_pairs(node) if level == 0)
                continue
            if kind is not ast.Attribute or id(node) in inner:
                continue
            chain = _name_chain(node)
            if chain is None:
                continue
            for target in _resolve_chain(scope, chain):
                if target[0] == "module":
                    modules.add(".".join(target[1]))
                    continue
                if target[0] == "global":
                    global_chains.add(target[1])
                    where, path = module_id, target[1]
                else:
                    if target[1] not in inside_ids:
                        cell_chains.add(target[2])
                    where, path = target[1], target[2]
                # Once per chain: a rebinding's own targets are not looked up
                # again (`x = x.left` under `global x` starts with `x` too).
                for extra in rebinds.get((where, path[0]), ()):
                    if extra[0] == "module":
                        rebound.add(("module", extra[1] + path[1:]))
                    elif extra[0] == "global":
                        rebound.add(("global", extra[1] + path[1:]))
    result = (
        frozenset(modules),
        frozenset(global_chains),
        frozenset(cell_chains),
        frozenset(rebound),
    )
    readings[key] = result
    return result


#: The types a namespace value is checked against, looked up once (``types``
#: is loaded with the interpreter). LazyImportType is new in 3.15.
_MODULE_TYPE = type(functools)
_LAZY_IMPORT_TYPE = getattr(__import__("types"), "LazyImportType", None)
#: The descriptor that hands out a module's ``__dict__`` without an
#: attribute lookup (``_module_attr``).
_MODULE_DICT = _MODULE_TYPE.__dict__["__dict__"]


def _unloaded_lazy(value) -> bool:
    """Whether ``value`` is a module ``importlib.util.LazyLoader`` made (as
    ``lazy_loader.load`` does) whose file has not run: its class runs the file
    on the first attribute read. Decided by type alone, so nothing is read
    from ``value`` (an ``isinstance`` check the module fails would read its
    ``__class__``). Only LazyLoader's class: ``module_from_spec`` filled its
    dict (``_module_attr``), while another class that hooks every read
    (``lazy_import``'s, apipkg's aliases) keeps no file there, so such a
    module is read as it always was. None can exist before ``importlib.util``
    is imported, so it is not imported here."""
    import sys

    lazy = getattr(sys.modules.get("importlib.util"), "_LazyModule", None)
    return isinstance(lazy, type) and issubclass(type(value), lazy)


def _module_attr(module, name: str, default=None):
    """``getattr(module, name, default)``, unless LazyLoader made the module
    and its file has not run (``_unloaded_lazy``): then from the module's own
    dict, through ModuleType's descriptor, where ``module_from_spec`` put
    ``__name__``, ``__file__``, ``__path__`` and ``__spec__`` before LazyLoader
    swapped its class. So the record reads what it would once the module ran,
    without running it: an error from that import would reach no one, and the
    user's own first read would then get an AttributeError instead of the
    error. ``name`` ``"__dict__"`` gives that dict itself."""
    if not _unloaded_lazy(module):
        return getattr(module, name, default)
    try:
        found = _MODULE_DICT.__get__(module)
    except Exception:  # noqa: BLE001 - no dict of its own: nothing to read
        return default
    return found if name == "__dict__" else found.get(name, default)


def _module_name_of(value) -> tuple[str | None, bool] | None:
    """For a module, or on 3.15 a lazy import (PEP 810) of one, ``(its name,
    whether it is lazy)``; the name is None when none can be read. None for
    any other value. A module's ``__name__`` is read (``_module_attr``, so a
    LazyLoader module is not imported); a lazy proxy is not asked for
    anything (``_lazy_import_name``). Raises what an ordinary module's
    ``__getattr__`` raises, other than AttributeError."""
    kind = type(value)
    if kind is _LAZY_IMPORT_TYPE:
        return _lazy_import_name(value), True
    if issubclass(kind, _MODULE_TYPE):
        name = _module_attr(value, "__name__")
        return (name if isinstance(name, str) else None), False
    return None


def _chain_bases(name: str, value) -> tuple[str, ...]:
    """The modules an attribute chain on the global ``name`` can start from,
    when the namespace binds it to ``value``: a module's name. On 3.15 a lazy
    proxy names ``pkg.sub`` for ``lazy import pkg.sub``, which binds ``pkg``
    to the package, and alike for ``lazy import pkg.sub as s`` and ``lazy
    from pkg import sub``, which bind the submodule. Bound as its first
    component, it stands for either the package or the full name (``lazy
    from pkg import pkg``), so both are bases: a reading that names no file
    costs a lookup, and one that is missed is a missed edit. Otherwise the
    full name. None of it for any other value."""
    try:
        found = _module_name_of(value)
    except Exception:  # noqa: BLE001 - a value that resists inspection
        return ()
    if found is None or found[0] is None:
        return ()
    full, lazy = found
    if not lazy:
        return (full,)
    top = full.partition(".")[0]
    if name != top:
        return (full,)
    return (top,) if full == top else (top, full)


def _definition_site(code, text: str) -> tuple | None:
    """``(tree, nodes)``: the syntax tree of ``text``, a text of the code's
    cell as ``compile`` saw it (``_cell_texts``), and the nodes in it that
    define a function: the ``def`` named like it whose first line (or a
    decorator's, which is a decorated function's first line) is the code's,
    or for a lambda the lambdas on its line, so a lambda passed to
    ``run(...)`` does not bring the grid. None when the text does not parse
    or names something else there. One lookup, so the nodes are the tree's
    own."""
    import ast

    tree = _cell_tree([text])
    if tree is None:
        return None
    line = code.co_firstlineno
    if code.co_name == "<lambda>":
        found = [
            n for n in ast.walk(tree) if type(n) is ast.Lambda and n.lineno == line
        ]
        return (tree, sorted(found, key=lambda n: n.col_offset)) if found else None
    for node in ast.walk(tree):
        if (
            type(node) in (ast.FunctionDef, ast.AsyncFunctionDef)
            and node.name == code.co_name
            and (
                node.lineno == line
                or any(d.lineno == line for d in node.decorator_list)
            )
        ):
            return tree, [node]
    return None


def _method_functions(value) -> list:
    """The functions a class attribute holds: a function, a static or class
    method's, a property's accessors, a ``functools.cached_property``'s, and
    through an ``lru_cache`` (``functools.cache``) wrapper. Not 3.14's
    ``__annotate__``, which holds a class body's annotations: the
    compiler's, not a method, and absent before 3.14."""
    import types

    lru = getattr(functools, "_lru_cache_wrapper", None)
    kind = type(value)
    found: list = []
    if kind is types.FunctionType or kind is lru:
        found = [value]
    elif kind is staticmethod or kind is classmethod:  # identity: see _notebook_writes
        found = [value.__func__]
    elif kind is property:
        found = [value.fget, value.fset, value.fdel]
    elif kind is functools.cached_property:
        found = [value.func]
    out = []
    for f in found:
        if type(f) is lru:
            f = vars(f).get("__wrapped__")
        if type(f) is types.FunctionType and f.__code__.co_name != "__annotate__":
            out.append(f)
    return out


#: The attribute of an IPython shell holding mushin's cell watch (a dict,
#: so a reloaded ``_resume`` finds the same one): ``pins`` maps ``id(cls)``
#: to ``(weakref, lines)``, the transformed text of the cell that made it;
#: ``running`` is the cells running now (a magic's nested cell too), each
#: ``(info, (raw text, {id(class): weakref}))`` with every notebook class
#: alive when the cell started (``_live_classes``), or ``(info, None)``
#: when the cell's text is unknown. Weak, so the watch keeps no superseded
#: class alive (a later cell's ``gc.collect()`` frees it); a class counts as
#: alive at the start only if its id's reference still gives that class.
_CELL_WATCH = "_mushin_cell_watch"
#: A ``class`` keyword at a line's start, after its indentation: where every
#: ``class`` statement of a kept cell's text starts (it is Python, magics
#: already transformed, and ``compile`` takes ``\r`` as a line end too).
#: ``_cell_imports`` parses only a text with one, or with the word ``import``.
_CLASS_LINE = re.compile(r"(?:^|[\r\n])[ \t\f]*class\b")


def _live_classes(notebook) -> dict:
    """``{id(cls): cls}`` for every live class whose ``__module__`` is the
    notebook's (``notebook``, its namespace's ``__name__``). Every class is a
    subclass of ``object``, so a walk from it through ``type``'s own
    ``__subclasses__`` finds them all, whatever holds them (a name, an
    instance, a list, nothing but a base) and whether or not the record
    reaches them. The slot is called directly and each module is read from
    the class's own dict and compared through ``str``'s slot, so no
    notebook hook runs (a metaclass's own ``__subclasses__`` neither)."""
    subclasses = type.__dict__["__subclasses__"]
    own_dict = type.__dict__["__dict__"]
    found: dict = {}
    seen = {id(object)}
    stack = [object]
    while stack:
        for sub in subclasses(stack.pop()):
            if id(sub) in seen:
                continue
            seen.add(id(sub))
            stack.append(sub)
            module = own_dict.__get__(sub).get("__module__")
            if issubclass(type(module), str) and str.__eq__(module, notebook) is True:
                found[id(sub)] = sub
    return found


def _alive_at(snapshot: dict, cls) -> bool:
    """Whether ``cls`` was alive when the cell whose ``snapshot`` it is
    started: its id's weak reference still gives this class. A snapshot an
    older ``_resume`` of this watch wrote before a reload (its ``pre`` stays
    registered) holds the class itself, which is compared, never called:
    calling a class would run its notebook code."""
    ref = snapshot.get(id(cls))
    if type(ref) is not _weakref.ref:
        return ref is cls
    return ref() is cls


def _listed(cls) -> bool:
    """Whether a base still lists ``cls`` among its subclasses (``type``'s
    own slots, so no hook runs). A class the collector freed but that lives
    on is not: one a finalizer brought back before 3.15 (its weak references
    are cleared first; 3.15 keeps them, and the class its pin), or one
    ``gc.DEBUG_SAVEALL`` keeps in ``gc.garbage``, on every version."""
    subclasses = type.__dict__["__subclasses__"]
    bases = type.__dict__["__bases__"].__get__(cls)
    return any(sub is cls for base in bases for sub in subclasses(base))


def _live_pin(state: dict, cls):
    """The lines ``cls`` is pinned to in the watch ``state``, or None."""
    pin = state["pins"].get(id(cls))
    return pin[1] if pin is not None and pin[0]() is cls else None


def _shell():
    """The running IPython shell, or None; IPython is never imported here."""
    import sys

    ipython = sys.modules.get("IPython")
    if ipython is None or _unloaded_lazy(ipython):
        return None  # a LazyLoader IPython that has not run has no shell
    get = getattr(ipython, "get_ipython", None)
    return get() if callable(get) else None


def _cell_watch(register: bool = True) -> dict | None:
    """The shell's cell watch (``_CELL_WATCH``), registering its two event
    callbacks the first time (``register``); None outside a shell. Best
    effort: an IPython that refuses the callbacks leaves a watch without
    them, which pins nothing, and no later call registers again."""
    try:
        shell = _shell()
        if shell is None:
            return None
        state = getattr(shell, _CELL_WATCH, None)
        if type(state) is dict:
            return state
        if not register:
            return None
        # IPython's static transforms only (magics, `!`, `?`): its full
        # `transform_cell` runs the prefilter on a one-line cell, which reads
        # the namespace (`isinstance`), and after a cell that can run a
        # notebook object's hook in the callback.
        manager = getattr(shell, "input_transformer_manager", None)
        transform = getattr(manager, "transform_cell", None) or shell.transform_cell
        state = {"pins": {}, "running": [], "transform": transform, "texts": {}}

        def pre(info=None) -> None:
            try:
                running = state["running"]
                if len(running) > 8:  # cells whose end never fired
                    running.clear()
                entry = None
                try:
                    raw = getattr(info, "raw_cell", None)
                    if type(raw) is str:
                        # Every notebook class alive now, whatever the text
                        # says or holds it: one alive at the end and not now
                        # was made by the cell. By weak reference, checked by
                        # identity, so a reused id is never taken for it.
                        notebook = shell.user_ns.get("__name__")
                        live = _live_classes(notebook)
                        entry = (raw, {k: _weakref.ref(c) for k, c in live.items()})
                except Exception:  # noqa: BLE001 - the cell still ends at post
                    entry = None
                running.append((info, entry))
                try:
                    _keep_cell_text(state, info)
                except Exception:  # noqa: BLE001 - its kept lines are read then
                    pass
            except Exception:  # noqa: BLE001 - a callback must never raise
                pass

        def post(result=None) -> None:
            # IPython fires post without pre for an empty cell (a magic's
            # empty body): end the cell whose info this result carries. An
            # interrupted cell's result can carry a new info around the same
            # raw text, and ipykernel can pass no result at all: then the
            # raw text, or the newest cell.
            try:
                running = state["running"]
                if not running:
                    return
                info = getattr(result, "info", None)
                raw = getattr(info, "raw_cell", None)
                found = None
                for i in range(len(running) - 1, -1, -1):
                    if running[i][0] is info:
                        found = i
                        break
                if found is None and raw is not None:
                    for i in range(len(running) - 1, -1, -1):
                        if getattr(running[i][0], "raw_cell", None) is raw:
                            found = i
                            break
                if found is None and result is None:
                    found = len(running) - 1
                if found is not None:
                    entry = running.pop(found)[1]
                    if entry is not None:
                        _pin_classes(state, shell.user_ns, entry)
            except Exception:  # noqa: BLE001 - a callback must never raise
                pass

        # The state first, so a failure below cannot leave callbacks that
        # the next call would register again.
        setattr(shell, _CELL_WATCH, state)
        added = []
        try:
            for event, callback in (("pre_run_cell", pre), ("post_run_cell", post)):
                shell.events.register(event, callback)
                added.append((event, callback))
        except Exception:
            for event, callback in added:
                try:
                    shell.events.unregister(event, callback)
                except Exception:  # noqa: BLE001 - best effort
                    pass
            raise
        return state
    except Exception:  # noqa: BLE001 - no watch: classes go to the kept cells
        return None


def _keep_cell_text(state: dict, info) -> None:
    """Keep the text the cell starting with ``info`` compiles as in the
    watch ``state`` (``_compiled_texts`` reads it) when the shell's history
    may not hold it and it matters: a cell holding a ``_SPLIT_ONLY``
    character, whose kept lines are not what ``compile`` saw, and any cell
    run without being stored (a magic's inner cell), which can keep the
    same lines as a stored one holding such a character. The text is the
    shell's own (``transformed_cell``, IPython 9.4 and later, with every
    input transformer's change), else the static transform's. A transform
    never adds such a character (it writes a magic's body as an escaped
    string), so a stored cell whose raw text holds none is not transformed.
    The newest ``_SPLIT_TEXTS_MAX`` texts, each once."""
    raw = getattr(info, "raw_cell", None)
    if type(raw) is not str:
        return
    unstored = getattr(info, "store_history", None) is False
    if not unstored and _SPLIT_ONLY.search(raw) is None:
        return
    text = getattr(info, "transformed_cell", None)
    if type(text) is not str:
        text = state["transform"](raw)
    if type(text) is not str or (not unstored and _SPLIT_ONLY.search(text) is None):
        return
    texts = state.setdefault("texts", {})
    text = text.rstrip("\n")
    texts.pop(text, None)  # the newest last
    texts[text] = None
    while len(texts) > _SPLIT_TEXTS_MAX:
        del texts[next(iter(texts))]


def _pin_classes(state: dict, namespace: dict, entry, live=None) -> None:
    """Pin each class the cell ``entry`` (``(raw, classes)``) made to the
    cell's transformed text: every notebook class alive now that was not
    when the cell started (``_live_classes``), however it is held, unless
    its qualname is a function's local one (``make.<locals>.C``, read from
    the function's cell). The first pin wins: a magic's nested cell
    (``%%capture``) ends before the magic's own cell, and only its text
    holds the statement. Nothing is parsed here; a record reads the text
    (``_class_sites``), and a class whose text holds no statement of it
    (``%%time``, ``exec``, a factory's call, a copy) is ambiguous. ``live``
    is ``_live_classes``', when the caller has it."""
    raw, before = entry
    pins = state["pins"]
    if live is None:
        live = _live_classes(namespace.get("__name__"))
    made = [
        cls
        for cls in live.values()
        if not _alive_at(before, cls)
        and "<locals>" not in type.__dict__["__qualname__"].__get__(cls)
        and _live_pin(state, cls) is None
    ]
    if not made:
        return
    lines = state["transform"](raw).splitlines(True)
    if len(pins) > 4096:  # drop the pins of classes that are gone
        for gone in [k for k, (ref, _) in pins.items() if ref() is None]:
            del pins[gone]
    for cls in made:
        pins[id(cls)] = (_weakref.ref(cls), lines)


def _pinned_cell(cls, namespace: dict) -> tuple[bool, list | None]:
    """``(pinned, lines)``: whether the shell's cell watch saw the cell that
    made ``cls`` run, and that cell's transformed text (one may hold no
    statement of the class: ``%%time``, ``exec``, a factory's call; see
    ``_class_sites``). Pinned when the cell ended, or, for a record taken
    inside running cells, now: the newest running cell the class was not
    alive at the start of has what it made so far pinned (``_pin_classes``).
    A cell started after the class was made (a nested ``run_cell``) is
    passed over; once the cell that made it is found, the cells passed over
    have their own classes pinned first, newest first. One whose text is
    unknown may have made it, so the walk stops there. ``(True, [])`` is a
    class whose cell is lost (one in its lineage was collected but lives
    on: a finalizer brought it back, or ``gc.DEBUG_SAVEALL`` kept it):
    pinned to no text, so ambiguous."""
    state = _cell_watch(register=False)
    if state is None:
        return False, None
    lines = _live_pin(state, cls)
    if lines is None:
        passed: list = []
        for _, entry in reversed(state["running"]):
            if entry is None:
                break  # its text is unknown: no pin to the cell around it
            if _alive_at(entry[1], cls):
                passed.append(entry)  # started after the class was made
                continue
            # The cells passed over claim their own classes first, newest
            # first, so this one's pin takes only what it made itself.
            live = _live_classes(namespace.get("__name__"))
            for inner in passed:
                _pin_classes(state, namespace, inner, live)
            _pin_classes(state, namespace, entry, live)
            break
        lines = _live_pin(state, cls)
    if lines is None:
        mro = type.__dict__["__mro__"].__get__(cls)
        if not all(_listed(k) for k in mro[:-1]):
            # A class in its lineage that no base lists was collected but
            # lives on (a finalizer brought it back, or `gc.DEBUG_SAVEALL`
            # kept it): its pin, and the liveness walk's way to it and to
            # every class made on it, are gone. Its cell is lost: ambiguous.
            # Checked on the whole lineage, so the version does not matter.
            return True, []
    return lines is not None, lines


#: A per-process token and a counter per object (a class or a function),
#: for a definition that cannot be told from what the kernel keeps: a class
#: whose statement cannot be told from several kept texts, or (3.11/3.12)
#: from two of its cell's own statements that both run; a function whose
#: definition is not found at its code's line (``_ambiguous_own``).
_PROCESS_TOKEN: list = []
_CLASS_GENERATIONS: dict = {}
_GENERATION_COUNTER = itertools.count()


def _ambiguous_own(obj, kind: str = "class") -> str:
    """A class's or a function's (``kind``) own digest when its definition
    cannot be told: unlike any digest an earlier process or object wrote,
    and the same while this object is the one bound (a recompute, never a
    wrong reuse)."""
    import os
    import uuid

    if not _PROCESS_TOKEN or _PROCESS_TOKEN[0][0] != os.getpid():
        # A forked child inherits the list: a new one per process id.
        _PROCESS_TOKEN[:] = [(os.getpid(), uuid.uuid4().hex)]
    hit = _CLASS_GENERATIONS.get(id(obj))
    if hit is None or hit[0]() is not obj:
        if len(_CLASS_GENERATIONS) > 4096:
            for key in [k for k, (r, _) in _CLASS_GENERATIONS.items() if r() is None]:
                del _CLASS_GENERATIONS[key]
        hit = (_weakref.ref(obj), next(_GENERATION_COUNTER))
        _CLASS_GENERATIONS[id(obj)] = hit
    return _short_hash(f"{kind}\n?\n{_PROCESS_TOKEN[0][1]}\n{hit[1]}".encode())


def _class_sites(
    cls, methods, namespace: dict, class_texts, compiled: dict | None = None
) -> tuple[list, bool, bool]:
    """``(sites, ambiguous, later)``: the ``class`` statement that defined
    ``cls``, as ``[(tree, nodes)]`` (``inspect.getsource`` cannot find a class
    in a notebook), from the first of these that answers:
    - a method, whose code names the cell: the innermost statement of its
      name spanning the method's first line, in the cell's text as
      ``compile`` saw it (``_cell_texts``, with ``compiled``), when that
      text can be told;
    - 3.14's ``__annotate_func__`` (a class with annotations), the same way;
    - the cell the shell's watch saw make it (``_pinned_cell``). When that
      cell states no such class, code it ran made it, from text that is not
      kept (``%%time``, an ``exec`` string, ``%run``) or from a kept
      statement (a ``global`` factory, a copy such as
      ``dataclass(slots=True)(C)``, ``exec(In[n])``), which cannot be told:
      ambiguous. So is a class whose cell is lost (``_pinned_cell`` gives
      it no text): never read from the kept texts;
    - the kept cells' texts with a statement of its qualname
      (``class_texts(qualname)``, None when the cells could not be scanned).
    In a text, every statement of the qualname counts (an ``if``'s two
    branches: which one runs is a value), but on 3.13+ only those at the
    class's ``__firstlineno__`` (the first decorator's line), when it has
    one: assigning a class's ``__module__`` deletes it. Two different
    ones among the cell's own statements that can both run (``_exclusive``),
    which 3.11 and 3.12 cannot tell apart, are ambiguous: a record can stand
    between them. Inside a function's or a class's body, they run as one step,
    and which object comes out is a value. Several kept texts with different
    statements are ambiguous (which is in force cannot be told) and all of
    them are read.
    ``later``: found otherwise than through a method, so main's record had
    no reading of it (``_notebook_entries`` follows it after main's seeds).
    Kept statements of the qualname, none at the first line, are ambiguous.
    No site when none is kept, or (3.13+) for a class no ``class`` statement
    made (``type()``, ``make_dataclass``: no ``__static_attributes__``): its
    digest never changes, so it is not compared."""
    import ast
    import sys
    import types

    name = type.__dict__["__name__"].__get__(cls)
    qualname = type.__dict__["__qualname__"].__get__(cls)
    own_dict = type.__dict__["__dict__"].__get__(cls)
    annotate = own_dict.get("__annotate_func__")
    body = [(fn, False) for fn in methods]
    if type(annotate) is types.FunctionType:
        body.append((annotate, True))
    for fn, later in body:
        code = fn.__code__
        lines = _cell_lines(code.co_filename)
        found = []
        for text in _cell_texts(lines, compiled) if lines is not None else []:
            tree = _cell_tree([text])
            if tree is None:
                continue
            best = None
            for node in ast.walk(tree):
                if (
                    type(node) is ast.ClassDef
                    and node.name == name
                    and _first_line(node)
                    <= code.co_firstlineno
                    <= (node.end_lineno or 0)
                    and (best is None or node.lineno >= best.lineno)
                ):
                    best = node
            if best is not None:
                found.append((tree, best))
        # The code came from one of the texts its cell may have been compiled
        # from (`_cell_texts`), so from one that holds a statement there. When
        # those differ, which is in force cannot be told by line: the pin or
        # the kept cells' texts decide.
        if len(found) == 1 or (
            found and len({_canonical_dump(best) for _, best in found}) == 1
        ):
            tree, best = found[0]
            return [(tree, [best])], False, later
    # A class body's compile sets both names on 3.13+. Assigning `__module__`
    # deletes `__firstlineno__` (a line in another module means nothing) but
    # keeps `__static_attributes__`, so only the latter tells whether a
    # `class` statement made the class; without a first line, the statements
    # are read as on 3.11/3.12.
    if sys.version_info >= (3, 13):
        if type(own_dict.get("__static_attributes__")) is not tuple:
            return [], False, True  # no `class` statement made it
    first = own_dict.get("__firstlineno__")
    if type(first) is not int:
        first = None
    dumps: dict[int, str] = {}

    def dump(node) -> str:
        if id(node) not in dumps:
            dumps[id(node)] = _canonical_dump(node)
        return dumps[id(node)]

    def statements(tree) -> tuple[list, bool]:
        """The text's statements of the qualname (on 3.13+, at its first
        line), sorted; and whether two different ones of the cell's own can
        both run, so either could be in force at a record taken between."""
        found = [
            (node, path, top)
            for node, q, path, top in _class_nodes(tree)
            if q == qualname and (first is None or _first_line(node) == first)
        ]
        both = any(
            dump(a) != dump(b) and not _exclusive(pa, pb)
            for i, (a, pa, ta) in enumerate(found)
            for b, pb, tb in found[i + 1 :]
            if ta and tb
        )
        return sorted((node for node, _, _ in found), key=dump), both

    pinned, lines = _pinned_cell(cls, namespace)
    if pinned:
        tree = _cell_tree(lines)
        nodes, siblings = statements(tree) if tree is not None else ([], False)
        if nodes:
            return [(tree, nodes)], siblings, True
        # The cell states no such class, so code it ran made it, and whether
        # from a kept statement cannot be told. Reading one would miss a
        # `%%time` cell's edits; reading none, a copy's. Ambiguous re-runs.
        return [], True, True
    texts = class_texts(qualname)
    if texts is None:
        return [], True, True
    groups: dict[str, list] = {}
    ambiguous = False
    for text in texts:
        tree = _cell_tree([text])
        nodes, siblings = statements(tree) if tree is not None else ([], False)
        if nodes:
            ambiguous |= siblings
            groups.setdefault("|".join(map(dump, nodes)), []).append((tree, nodes))
    if texts and not groups:
        # Kept statements of the qualname, none at the class's first line
        # (3.13+): IPython keeps a cell as `splitlines()` lines, so a form
        # feed adds a line `compile` never counted, in a cell whose text as
        # `compile` saw it is not known (`_cell_texts`). Which made it cannot
        # be told: ambiguous, not a constant digest that misses its edits.
        return [], True, True
    sites = [site for key in sorted(groups) for site in groups[key]]
    return sites, ambiguous or len(groups) > 1, True


def _cell_function(value, namespace):
    """A function defined in a cell of ``namespace``, through decorators'
    ``__wrapped__``, a library's too (``@contextmanager``,
    ``@torch.no_grad()``), and through a ``functools.partial``'s function
    (its bound arguments are not compared, as for a partial task): None for
    anything else. Only a function's or an ``lru_cache`` wrapper's own
    ``__dict__`` is read, so an arbitrary object (a lazy proxy) is never
    asked for an attribute."""
    import types

    for _ in range(8):
        kind = type(value)
        if kind is types.FunctionType:
            if (
                value.__globals__ is namespace
                and _cell_lines(value.__code__.co_filename) is not None
            ):
                return value
            value = value.__dict__.get("__wrapped__")
        elif kind is getattr(functools, "_lru_cache_wrapper", None):
            value = vars(value).get("__wrapped__")
        elif kind is functools.partial:
            value = value.func
        else:
            return None
    return None


def _notebook_class(value, namespace):
    """``value`` when it is a class defined in ``namespace``, else None."""
    if not issubclass(type(value), type):
        return None
    try:
        module = vars(value).get("__module__")
    except TypeError:
        return None
    return value if module == namespace.get("__name__") else None


def _class_methods(cls, namespace) -> list:
    """The functions defined in a notebook class's body, through their
    decorators: direct members only, so a function a method defines and
    stores on the class as it runs (``Model.f.<locals>.g``) is not one."""
    out = []
    for value in vars(cls).values():
        for fn in _method_functions(value):
            fn = _cell_function(fn, namespace)
            if (
                fn is not None
                and fn.__qualname__.rpartition(".")[0] == cls.__qualname__
            ):
                out.append(fn)
    return out


#: How far the write scan looks through containers, closures and defaults,
#: how large a container it walks, and how many objects it takes in all.
_WRITE_SCAN_DEPTH = 3
_WRITE_SCAN_CONTAINER = 256
_WRITE_SCAN_MAX = 20_000


def _notebook_writes(namespace: dict, roots) -> frozenset | None:
    """The global names any of a notebook's functions rebinds (``global
    helper; helper = fast``), or None past the scan's bound. Every function
    the namespace holds counts, and every one it can reach without running
    anything: through decorators, an ``lru_cache`` wrapper, a ``partial``
    (its arguments too), a bound method, a class's members (its methods,
    nested classes and class attributes), an instance's class, a closure's
    cells and a function's defaults, a class's bases, and lists, tuples,
    sets, deques and dicts (``defaultdict`` and ``OrderedDict`` too) of at most
    ``_WRITE_SCAN_CONTAINER`` items (``@HOOKS.append`` keeps a writer nowhere
    else). Only those objects count toward the bound, not the data beside
    them. A name rebound through ``globals()`` or ``exec`` is not seen. From
    bytecode, so a function whose text the kernel did not keep counts too.
    Taken from the whole namespace before the walk, not from what the walk
    reaches, since a name the run can rebind must not shape the record (see
    ``_notebook_entries``). Breadth first, each object at its least depth,
    and a container walked by its size alone, so the result does not depend
    on iteration order; it depends only on the notebook's definitions and
    the shape of what it holds."""
    import collections
    import types

    lru = getattr(functools, "_lru_cache_wrapper", None)
    # Exact types only, so no subclass's __iter__ or __len__ runs, and a
    # mapping read through dict's own iterator: an OrderedDict's looks each
    # key up again, which runs the key's __hash__ and raises KeyError once a
    # key's hash has changed since it went in.
    mappings = (dict, collections.defaultdict, collections.OrderedDict)
    containers = (list, tuple, set, frozenset, collections.deque, *mappings)
    callable_kinds = (types.FunctionType, lru, functools.partial, types.MethodType)
    # Types are matched by identity: `kind in containers` compares with ==,
    # which runs a notebook metaclass's __eq__, and one that returns
    # something true would have the scan iterate the notebook's own object.
    mapping_ids = frozenset(map(id, mappings))
    container_ids = frozenset(map(id, containers))
    callable_ids = frozenset(id(k) for k in callable_kinds if k is not None)
    functions: list = []
    seen: set[int] = set()
    # Whether a type's values can lead to a function, by the type's id: a
    # notebook holding thousands of numbers asks once per type, not per
    # number. The type is kept alongside, so its id is not reused.
    leads: dict[int, tuple[type, bool]] = {}
    level = [
        value
        for name, value in list(namespace.items())
        if type(name) is str and not _kernel_name(name)
    ] + [root for _, root in roots]
    depth = 0
    while level and depth <= _WRITE_SCAN_DEPTH:
        nxt: list = []
        for value in level:
            kind = type(value)
            # Only what can lead to a function counts toward the bound: a
            # notebook's data (lists of numbers) must not turn the record off.
            if id(kind) not in leads:
                leads[id(kind)] = (
                    kind,
                    id(kind) in callable_ids
                    or id(kind) in container_ids
                    or issubclass(kind, type)
                    or _notebook_class(kind, namespace) is not None,
                )
            if not leads[id(kind)][1]:
                continue
            if id(value) in seen:
                continue
            seen.add(id(value))
            if len(seen) > _WRITE_SCAN_MAX:
                return None
            if kind is types.FunctionType:
                if value.__globals__ is namespace:
                    functions.append(value)
                nxt.append(value.__dict__.get("__wrapped__"))
                nxt.extend(value.__defaults__ or ())
                nxt.extend((value.__kwdefaults__ or {}).values())
                for cell in value.__closure__ or ():
                    try:
                        nxt.append(cell.cell_contents)
                    except ValueError:  # an empty cell
                        pass
            elif kind is lru:
                nxt.append(vars(value).get("__wrapped__"))
            elif kind is functools.partial:
                nxt.extend([value.func, *value.args, *(value.keywords or {}).values()])
            elif kind is types.MethodType:
                nxt.extend([value.__func__, value.__self__])
            elif id(kind) in container_ids:
                if len(value) <= _WRITE_SCAN_CONTAINER:
                    nxt.extend(dict.values(value) if id(kind) in mapping_ids else value)
            elif _notebook_class(value, namespace) is not None:
                try:
                    members = list(vars(value).values())
                except TypeError:
                    continue
                for member in members:
                    nxt.extend(_method_functions(member))
                    nxt.append(member)
                # Its bases too, as the walk follows them: a writer can sit in a
                # base no name holds (`class Model(Model)`, a decorator's subclass).
                nxt.extend(value.__mro__[1:])
            elif _notebook_class(kind, namespace) is not None:
                nxt.append(kind)  # an instance: its class
        level, depth = nxt, depth + 1
    writes: set[str] = set()
    for fn in functions:
        writes |= _code_names(fn.__code__)[1]
    return frozenset(writes)


def _notebook_object(value, namespace):
    """What a value stands for in the notebook's code: a function defined in
    a cell (see ``_cell_function``), a class defined there, an instance's
    class (its methods run), or for a bound method its instance's (or its
    class method's) class, since the method can call the others through
    ``self``; None for anything else. One resolver for the roots and the
    names the code reads."""
    import types

    if type(value) is types.MethodType:
        owner = value.__self__
        cls = _notebook_class(owner, namespace) or _notebook_class(
            type(owner), namespace
        )
        if cls is not None:
            return cls
    found = _cell_function(value, namespace) or _notebook_class(value, namespace)
    if found is None and _notebook_class(type(value), namespace) is not None:
        found = type(value)
    return found


def _components(children: dict) -> dict:
    """``{node: component index}`` for a graph ``{node: [child, ...]}``, by
    strongly connected component (iterative Tarjan), indexed in the order
    Tarjan closes them: a component is closed after every component it
    reaches, so an edge between two components points to a lower index."""
    index: dict = {}
    low: dict = {}
    on_stack: set = set()
    stack: list = []
    comp_of: dict = {}
    closed = 0
    for start in children:
        if start in index:
            continue
        index[start] = low[start] = len(index)
        stack.append(start)
        on_stack.add(start)
        work = [(start, iter(children[start]))]
        while work:
            node, pending = work[-1]
            for child in pending:
                if child not in index:
                    index[child] = low[child] = len(index)
                    stack.append(child)
                    on_stack.add(child)
                    work.append((child, iter(children[child])))
                    break
                if child in on_stack:
                    low[node] = min(low[node], index[child])
            else:
                work.pop()
                if work:
                    parent = work[-1][0]
                    low[parent] = min(low[parent], low[node])
                if low[node] == index[node]:
                    while True:
                        member = stack.pop()
                        on_stack.discard(member)
                        comp_of[member] = closed
                        if member == node:
                            break
                    closed += 1
    return comp_of


def _maybe_project(name: str, foreign_tops: dict) -> bool:
    """False when ``name``'s top-level module is foreign as a whole
    (``_foreign_top``), decided once per top-level name in
    ``foreign_tops``."""
    top = name.partition(".")[0]
    if top not in foreign_tops:
        foreign_tops[top] = _foreign_top(top)
    return not foreign_tops[top]


def _parameter_defaults(fn) -> dict:
    """A function's parameters that have a default, by name, with the value
    its ``__defaults__`` or ``__kwdefaults__`` holds."""
    code = fn.__code__
    positional = code.co_varnames[: code.co_argcount]
    out: dict = {}
    values = fn.__defaults__
    if type(values) is tuple and len(values) <= len(positional):
        names = positional[len(positional) - len(values) :]
        out.update(zip(names, values, strict=True))
    keyword = fn.__kwdefaults__
    if type(keyword) is dict:
        end = code.co_argcount + code.co_kwonlyargcount
        kwonly = set(code.co_varnames[code.co_argcount : end])
        out.update((k, v) for k, v in keyword.items() if k in kwonly)
    return out


def _notebook_entries(
    namespace: dict,
    roots,
    cell_bindings: dict,
    class_texts,
    compiled=None,
    annotations: bool = True,
) -> tuple[dict[str, str], list[str], list[str]] | object | None:
    """``(entries, modules, added)``: the entries of a notebook's code the
    roots reach; the modules their definitions name (see ``_unit_reading``),
    through the closure or the namespace, as main read them; and what only
    the later readings add (a parameter's default value, a rebinding
    elsewhere in the cell, and on 3.15 the other reading of a lazy proxy of a
    kept cell's import, ``cell_bindings`` from ``_lazy_bindings``; a class
    with no method of its own, ``class_texts``: see ``_class_sites``; what
    the definitions only annotations name reach). A
    cell's text is read as ``compile`` saw it (``compiled``, from
    ``_compiled_texts``: see ``_cell_texts``). Both are
    to follow as files; ``_notebook_record`` drops the foreign ones. Entries
    are ``{"<name> (notebook)": digest}`` for each name their code looks up
    (and each root by its name) that stands for a function or class defined
    in a cell, and with ``annotations``, each name an annotation of their
    definitions reads (``_annotation_names``), since a reader of the hints
    resolves it: followed after the code's names, as one more source of
    names, so it adds entries and never changes one the code's names give.
    A name is followed to what the namespace holds when the run starts, as
    the code's names are: before 3.14, an annotation that is no string
    holds what its name held when its cell ran. None when the code's names
    alone reach past the object bound, and ``_ANNOTATIONS_OVER`` when only
    what the annotations add does: ``_notebook_record`` then takes the
    record again without annotations, as it does when this raises, and
    warns. A
    function is its definition's syntax tree; a class its ``class``
    statement; an instance, a bound method's instance, its class. A digest
    covers what its object reaches through edges the run cannot move: a
    class's methods and notebook bases, a wrapper's ``__wrapped__``.

    No value is compared, a closure's or a default's contents neither: a
    value is only safe to compare when every writer of it is found, and in a
    notebook a writer can sit wherever a value can. A name any of the
    notebook's functions rebinds (``global helper; helper = fast``, see
    ``_notebook_writes``) is not followed: what it holds when the run starts
    can be gone by the next. A record whose code's names reach past its
    object bound has no notebook entries and no modules (with a warning):
    which objects a cut walk took depends on its order. Objects are
    inspected by type, and only a function's own ``__dict__`` and a module's
    ``__name__`` (``_module_attr``, as ``_namespace_modules`` reads it) are
    read, so neither a lazy proxy nor a LazyLoader module is resolved."""
    import types

    def resolve(value):
        return _notebook_object(value, namespace)

    over = [False]
    rebound = _notebook_writes(namespace, roots)
    if rebound is None:  # past the scan's bound: which writes it saw is unknown
        over[0] = True
        rebound = frozenset()

    # uid -> [kind, object, children, methods]
    units: dict[int, list] = {}
    base_modules: set[str] = set()
    codes: list = []
    # What only the annotations reach (``annotating`` while they are
    # followed): main's record had none of it, so whatever it names is
    # followed after main's seeds, as a ``later`` class's is.
    annotating = [False]
    extension: set[int] = set()
    extension_bases: set[str] = set()

    def visit(obj) -> int | None:
        """Take a function or class into ``units``; None past the bound."""
        if id(obj) in units:
            return id(obj)
        if len(units) >= _NOTEBOOK_MAX_OBJECTS:
            over[0] = True
            return None
        unit = units[id(obj)] = [None, obj, [], []]
        if annotating[0]:
            extension.add(id(obj))
        if type(obj) is types.FunctionType:
            unit[0] = "function"
            codes.append(obj.__code__)
            # A notebook decorator's wrapper is a cell function itself.
            targets = [resolve(obj.__dict__.get("__wrapped__"))]
        else:
            methods = _class_methods(obj, namespace)
            unit[0], unit[3] = "class", methods  # each method adds its code
            bases = [(b, _notebook_class(b, namespace)) for b in obj.__bases__]
            targets = [*methods, *(nb for _, nb in bases)]
            for base, notebook_base in bases:
                if notebook_base is None:
                    # A base from a module: its module, by type, as
                    # _notebook_class reads it, whether or not the class's
                    # statement is found (_class_sites).
                    try:
                        module = vars(base).get("__module__")
                    except TypeError:
                        module = None
                    if isinstance(module, str):
                        into = extension_bases if annotating[0] else base_modules
                        into.add(module)
        for target in targets:
            uid = visit(target) if target is not None else None
            if uid is not None:
                unit[2].append(uid)
        return id(obj)

    root_units: dict[str, list[int]] = {}
    for key, root in roots:
        found = resolve(root)
        uid = visit(found) if found is not None else None
        if uid is not None:
            root_units.setdefault(key, []).append(uid)

    # Follow the names the reached code looks up, breadth first.
    followed: set[str] = set()
    named: dict[str, object] = {}
    done = [0]

    def follow_name(name: str) -> None:
        if name in followed or name not in namespace:
            return
        followed.add(name)
        if _kernel_name(name) or name in rebound:
            return
        found = resolve(namespace[name])
        if found is not None:
            named[name] = found
            visit(found)

    def follow_codes() -> None:
        while done[0] < len(codes):
            code = codes[done[0]]
            done[0] += 1
            for name in sorted(_code_names(code)[0]):
                follow_name(name)

    follow_codes()
    if over[0]:
        return None

    def sites_of(uid: int) -> tuple[list, bool, bool]:
        """``([(tree, nodes)], ambiguous, later)``: a unit's cell trees and its
        syntax nodes in them (a function's definition, a class's ``class``
        statement, see ``_class_sites``); none when its cell is not kept.
        A function is read from each text its cell may have been compiled
        from (``_cell_texts``). The code came from one of them, so from one
        holding its definition at the code's line: when those all define it
        alike, that definition is exact. None, or different ones, are
        ambiguous: a constant digest for "not found" would miss every edit."""
        kind, obj, _, methods = units[uid]
        if kind == "function":
            code = obj.__code__
            lines = _cell_lines(code.co_filename)
            texts = _cell_texts(lines, compiled) if lines is not None else []
            sites = [
                site
                for site in (_definition_site(code, text) for text in texts)
                if site is not None
            ]
            if len(sites) < 2:  # one text read, as for every ordinary cell
                return sites, not sites, False
            dumps = {
                "|".join(_canonical_dump(node) for node in nodes) for _, nodes in sites
            }
            return sites, len(dumps) != 1, False
        return _class_sites(obj, methods, namespace, class_texts, compiled)

    unit_sites: dict[int, tuple[list, bool, bool]] = {}

    def cached_sites(uid: int) -> tuple[list, bool, bool]:
        if uid not in unit_sites:
            unit_sites[uid] = sites_of(uid)
        return unit_sites[uid]

    # Then the names the reached definitions' annotations read, and what the
    # definitions they name reach, by their code and by their annotations in
    # turn. After the code's names, so what those reach is main's walk.
    if annotations:
        annotating[0] = True
        read: set[int] = set()
        while True:
            fresh = [uid for uid in units if uid not in read]
            if not fresh:
                break
            for uid in fresh:
                read.add(uid)
                names: set[str] = set()
                for _, nodes in cached_sites(uid)[0]:
                    names |= _annotation_names(nodes)
                for name in sorted(names):
                    follow_name(name)
            follow_codes()
            if over[0]:
                return _ANNOTATIONS_OVER

    def own(kind: str, nodes) -> str:
        """A unit's own definition, without what it reaches."""
        text = "?" if nodes is None else "|".join(_canonical_dump(n) for n in nodes)
        return _short_hash(f"{kind}\n{text}".encode())

    # A component hashes its members' own definitions and the digests of the
    # components it reaches, which close first, so a digest does not depend
    # on the order the walk took. Without captures the edges form no cycle
    # (methods, bases and __wrapped__ only point down); components keep that
    # true if one ever appears.
    for uid in units:
        cached_sites(uid)
    owns = {
        uid: (
            _ambiguous_own(units[uid][1], units[uid][0])
            if ambiguous
            else own(units[uid][0], sites[0][1] if sites else None)
        )
        for uid, (sites, ambiguous, _) in unit_sites.items()
    }

    # The project modules the reached definitions name: a cell's `import
    # pkg.sub` binds only `pkg`, so `pkg.sub.f` in a definition (its body, a
    # decorator, a base class) is what reaches the submodule, and an import
    # inside a function binds a local. By name, from the text the digests
    # hash, so what happens to be loaded does not count.
    # A chain skips only the kernel's own names: a name a notebook function
    # rebinds (a reload helper) still holds a module, and skipping it would
    # drop the submodule.
    def lazy_extra(name: str, found) -> tuple[str, ...]:
        """On 3.15, the readings a lazy proxy of a kept cell's import binding
        the namespace's ``name`` had before it resolved (``cell_bindings``),
        while ``name`` holds that module or a submodule of it (``found``, its
        ``_chain_bases``): once the proxy resolves, the record reads as it
        did before. Not while ``name`` holds another module (``import other
        as pkg`` after ``lazy import pkg.sub``)."""
        extra = cell_bindings.get(name)
        if not extra or not found or any(b.partition(".")[0] != name for b in found):
            return ()
        return (name, *sorted(extra))

    def follow(into: set, bases, rest) -> None:
        for base in bases:
            into.add(".".join((base, *rest)))

    modules: set[str] = set(base_modules)
    # What only this record's later readings give (a default, a rebinding,
    # a lazy proxy's other reading): main's had none of it, so it is followed
    # after every seed main had (``_record``).
    added: set[str] = set()
    added |= extension_bases
    for uid, (unit_site_list, _, later) in unit_sites.items():
        # A class found otherwise than through a method, or a definition only
        # an annotation reaches: main read nothing of it, so what it names is
        # followed after main's seeds.
        main_modules = set(modules) if later or uid in extension else None
        # A name a function around the unit binds to something unknown is a
        # free variable of the unit: its closure holds the value.
        kind, obj = units[uid][0], units[uid][1]
        free = {}
        defaults: dict = {}
        if kind == "function":
            # A function's closure has one cell per free variable.
            cells = obj.__closure__ or ()
            free = dict(zip(obj.__code__.co_freevars, cells, strict=False))
            defaults = _parameter_defaults(obj)
        for site in unit_site_list:
            # Each unit alone (a method in its class's statement and on its
            # own): the union does not depend on the order the walk took.
            unit_modules, global_chains, cell_chains, rebinding = _unit_reading(*site)
            modules |= unit_modules
            # The compiler's free variables decide (a walrus in a comprehension
            # binds in the enclosing function, which the scopes read as the
            # comprehension's): a chain on one asks the closure too.
            asked = cell_chains | {c for c in global_chains if c[0] in free}
            for chain in asked:
                if chain[0] not in free:
                    continue
                try:
                    value = free[chain[0]].cell_contents
                except ValueError:  # an empty cell: nothing bound yet
                    continue
                follow(modules, _chain_bases(chain[0], value), chain[1:])
            # The namespace too, for a free variable as well: its closure can be
            # empty now and filled during the run with what the syntax cannot
            # tell (`nonlocal pkg; pkg = importlib.import_module("pkg")`), and
            # main's record read the namespace's module of that name.
            for chain in global_chains:
                if chain[0] in namespace and not _kernel_name(chain[0]):
                    found = _chain_bases(chain[0], namespace[chain[0]])
                    follow(modules, found, chain[1:])
                    follow(added, lazy_extra(chain[0], found), chain[1:])
            # The floor: what main's reading names counts too, resolved as main
            # resolved it (the closure first, then the namespace), so this record
            # never holds less than main's did.
            floor_modules, floor_chains = _floor_reading(site[1])
            modules |= floor_modules
            for chain in floor_chains:
                extra: tuple[str, ...] = ()
                if chain[0] in free:
                    try:
                        found = _chain_bases(chain[0], free[chain[0]].cell_contents)
                    except ValueError:  # an empty cell: nothing bound yet
                        continue
                elif chain[0] in namespace and not _kernel_name(chain[0]):
                    found = _chain_bases(chain[0], namespace[chain[0]])
                    extra = lazy_extra(chain[0], found)
                else:
                    continue
                follow(modules, found, chain[1:])
                follow(added, extra, chain[1:])
            # A chain on one of the unit's own parameters that has a default: the
            # default is a value it can hold, which the syntax may not tell (`m=mod`
            # in a factory), read by type as a closure cell is.
            for chain in global_chains | floor_chains:
                if chain[0] in defaults:
                    follow(added, _chain_bases(chain[0], defaults[chain[0]]), chain[1:])
            # What a rebinding elsewhere in the tree can make a chain reach.
            for target in rebinding:
                if target[0] == "module":
                    added.add(".".join(target[1]))
                    continue
                name, rest = target[1][0], target[1][1:]
                if name in namespace and not _kernel_name(name):
                    found = _chain_bases(name, namespace[name])
                    follow(added, (*found, *lazy_extra(name, found)), rest)
        if main_modules is not None:
            added |= modules - main_modules
            modules = main_modules
    comp_of = _components({uid: unit[2] for uid, unit in units.items()})
    members: dict[int, list[int]] = {}
    for uid, ci in comp_of.items():
        members.setdefault(ci, []).append(uid)
    comp_digest: dict[int, str] = {}
    for ci in sorted(members):
        reached = {
            comp_of[c] for m in members[ci] for c in units[m][2] if comp_of[c] != ci
        }
        text = "\n".join(sorted(owns[m] for m in members[ci]))
        text += "\n--\n" + "\n".join(sorted({comp_digest[r] for r in reached}))
        comp_digest[ci] = _short_hash(text.encode())

    def digest(uid: int) -> str:
        return _short_hash(f"{owns[uid]}\n{comp_digest[comp_of[uid]]}".encode())

    entries: dict[str, str] = {}
    for key, uids in root_units.items():
        found = sorted({digest(u) for u in uids})  # roots sharing a name
        entries[f"{key} (notebook)"] = (
            found[0] if len(found) == 1 else _short_hash("\n".join(found).encode())
        )
    for name, obj in named.items():
        key = f"{name} (notebook)"
        if key not in entries:
            entries[key] = digest(id(obj))
    return entries, sorted(modules), sorted(added - modules)


def _error_kind(error: BaseException) -> str:
    """An exception's type name, read from its slot: its message is the
    notebook's own text, and `type(error).__name__` could run a notebook
    metaclass's property."""
    try:
        return type.__dict__["__name__"].__get__(type(error))
    except Exception:  # noqa: BLE001 - a name is not worth failing for
        return "an error"


def _warn_notebook_truncated() -> None:
    if not _NOTEBOOK_TRUNCATION_WARNED:
        _NOTEBOOK_TRUNCATION_WARNED.append(True)
        warn_best_effort(
            "resume/cache_dir: the notebook code this task reaches is larger "
            "than the record covers, so it is not compared; use a fresh "
            "working_dir after editing it.",
            stacklevel=3,
        )


def _warn_annotations_unrecorded(error: BaseException | None) -> None:
    """What only the annotations reach is not recorded: past the object bound
    (``error`` None), or reading it raised (its type, not its message, which
    can hold the notebook's own text)."""
    if not _NOTEBOOK_ANNOTATION_WARNED:
        _NOTEBOOK_ANNOTATION_WARNED.append(True)
        why = (
            "is larger than the record covers"
            if error is None
            else f"could not be read ({_error_kind(error)})"
        )
        warn_best_effort(
            "resume/cache_dir: the notebook code that the task's annotations "
            f"name {why}, so it is not compared; use a fresh working_dir after "
            "editing it.",
            stacklevel=3,
        )


def _warn_notebook_unrecorded(error: BaseException) -> None:
    """Warn, once per run (``driver_script_entries`` clears the flag, so a
    resume warns again), that a notebook's record could not be taken."""
    if _NOTEBOOK_FAILURE_WARNED:
        return
    _NOTEBOOK_FAILURE_WARNED.append(True)
    warn_best_effort(
        "resume/cache_dir: the notebook code this task reaches could "
        f"not be recorded ({_error_kind(error)}), so it is not compared; use a "
        "fresh working_dir after editing it.",
        stacklevel=3,
    )


def _warn_cells_unread(error: BaseException) -> None:
    """Warn, once per run like ``_warn_notebook_unrecorded``, that the
    modules the kept cells import could not be read (the notebook's own
    entries still count)."""
    if _CELL_SCAN_WARNED:
        return
    _CELL_SCAN_WARNED.append(True)
    warn_best_effort(
        "resume/cache_dir: the project modules the notebook's cells import "
        f"could not be read ({_error_kind(error)}), so an edit to one may go "
        "unnoticed; use a fresh working_dir after editing one.",
        stacklevel=3,
    )


def _warn_history_unread(error: BaseException) -> None:
    """Warn, once per run like ``_warn_cells_unread``, that the texts the
    shell compiled could not be read, so a cell holding a ``_SPLIT_ONLY``
    character is read as the kernel keeps it."""
    if _HISTORY_WARNED:
        return
    _HISTORY_WARNED.append(True)
    warn_best_effort(
        "resume/cache_dir: the shell's input history could not be read "
        f"({_error_kind(error)}), so code in a cell holding a form feed may "
        "not be compared; use a fresh working_dir after editing it.",
        stacklevel=3,
    )


def _notebook_record(notebooks: dict) -> tuple[dict[str, str], list[str], list[str]]:
    """``(entries, reached, later)`` for ``notebooks`` (``{id: (namespace,
    [(key, root)])}``): the notebook entries; the project modules their
    reached code names as main read them; and the rest, followed after every
    seed main had (``_record``), so a record cut by its file bound keeps what
    main's kept: what the later readings add (``_notebook_entries``) and what
    the kernel's kept cells import (``_kept_cell_reading``). The cells'
    modules do not depend on the walk, so they count when it passes its bound
    or fails. Best effort: when what only the annotations reach is past the
    object bound or cannot be read, the entries are taken again without them
    (as on main), with a warning; a notebook whose entries cannot be taken
    even so gives neither its entries nor its modules (as on main), and a
    scan of the cells
    that fails gives no cell modules, each with its own warning, since an
    edit then goes unnoticed (a notebook metaclass's attribute hook that
    raises, say)."""
    _cell_watch()  # a shell made after mushin was imported
    out: dict[str, str] = {}
    reached: set[str] = set()
    added: set[str] = set()
    cell_modules: set[str] = set()
    cell_bindings: dict = {}
    scan = None
    compiled: dict = {}
    try:
        # The texts `compile` saw for the cells whose kept lines are not it
        # (`_cell_texts`), for the scan and the definitions alike. Without
        # them, such a cell is read as kept, and the scan still runs.
        compiled = _compiled_texts()
    except Exception as error:  # noqa: BLE001 - never fail the record
        _warn_history_unread(error)
    try:
        scan = _scan_kept_cells(compiled)
        cell_modules, cell_bindings = _kept_cell_reading(scan)
    except Exception as error:  # noqa: BLE001 - never fail the record
        cell_modules, cell_bindings = set(), {}
        _warn_cells_unread(error)
    # The kept cells' `class` statements, from the same scan, indexed only if
    # a class with no method of its own needs them; None when the scan
    # failed (its warning is given above, and such a class is ambiguous).
    index: list = []

    def class_texts(qualname: str) -> list[str] | None:
        if not index:
            index.append(None if scan is None else _kept_class_index(scan))
        return None if index[0] is None else index[0].get(qualname, [])

    for namespace, roots in notebooks.values():
        try:
            lazy = _lazy_bindings(cell_bindings, namespace)
            args = (namespace, roots, lazy, class_texts, compiled)
            error: BaseException | None = None
            try:
                found = _notebook_entries(*args)
            except Exception as caught:  # noqa: BLE001 - taken again below
                found, error = _ANNOTATIONS_OVER, caught
            if found is _ANNOTATIONS_OVER:
                # What only the annotations reach is past the object bound, or
                # reading the definitions failed: what the annotations add
                # never costs what the code's names reach, so that is taken
                # alone. When that fails too, its own error is the one reported.
                found = _notebook_entries(*args, annotations=False)
                if found is not None:
                    _warn_annotations_unrecorded(error)
            if found is None:  # the code's names alone reach past the bound
                _warn_notebook_truncated()
                continue
            entries, names, more = found
            out.update(entries)
            reached.update(names)
            added.update(more)
        except Exception as error:  # noqa: BLE001 - never fail the record
            _warn_notebook_unrecorded(error)
    # One judgment per top-level name for both lists.
    foreign_tops: dict[str, bool] = {}
    reached = {m for m in reached if _maybe_project(m, foreign_tops)}
    later = (added | cell_modules) - reached
    later = {m for m in later if _maybe_project(m, foreign_tops)}
    return out, sorted(reached), sorted(later)


def _root_layers(root) -> list:
    """A root and what it wraps: a partial's function, a decorator's
    ``__wrapped__``, at most a few layers, each object once."""
    import inspect

    layers, seen = [], set()
    layer = root
    for _ in range(16):
        if layer is None or id(layer) in seen:
            break
        seen.add(id(layer))
        layers.append(layer)
        if isinstance(layer, functools.partial):
            layer = layer.func
        else:
            try:
                layer = inspect.getattr_static(layer, "__wrapped__", None)
            except Exception:  # noqa: BLE001 - an attribute that raises
                break
    return layers


def _bound_callables(value, depth: int = 0):
    """The functions, methods and classes a partial binds, in lists, tuples
    and dicts too: code the task runs, whose modules the record follows."""
    import types

    if depth > 4 or _unloaded_lazy(value):
        # A module binds no code here, and `isinstance` would read a
        # LazyLoader module's `__class__`, which imports it.
        return
    if isinstance(value, (types.FunctionType, types.MethodType, type)):
        yield value
    elif isinstance(value, functools.partial):
        yield from _bound_callables(value.func, depth + 1)
        for v in (*value.args, *(value.keywords or {}).values()):
            yield from _bound_callables(v, depth + 1)
    elif isinstance(value, (list, tuple, set, frozenset)):
        for v in value:
            yield from _bound_callables(v, depth + 1)
    elif isinstance(value, dict):
        for v in value.values():
            yield from _bound_callables(v, depth + 1)


def _code_global_names(code) -> set[str]:
    """The names a code object and the code nested in it look up."""
    import types

    names: set[str] = set()
    stack = [code]
    while stack:
        current = stack.pop()
        names.update(current.co_names)
        stack.extend(k for k in current.co_consts if isinstance(k, types.CodeType))
    return names


#: The key of a record's places for the fingerprint of ``pre_task``
#: (`code_fingerprint`): what the project files do not hold of it, the arguments
#: a partial binds, what it closes over, an object's state, and a lambda's own
#: text. The task's is a field of the cell's status, which mushin always wrote.
PRE_TASK_CODE = "pre_task code"


def _root_definitions(root, depth: int = 0):
    """``(namespace, names, object, depth)`` for each function or class that a
    root is or wraps, and for those that a partial or a bound method holds
    (``depth`` 1 and up): the globals it is defined in, the top-level names there
    that it starts from, and itself. A class says only its module's name, so in a
    worker, whose ``__main__`` is the launcher's, one of the driver's script or
    notebook has empty globals."""
    import sys
    import types

    for layer in _root_layers(root):
        if isinstance(layer, functools.partial):
            # Its bound arguments are not compared (as on main); the code it
            # binds is followed.
            if depth < 2:
                for value in _bound_callables(
                    [*layer.args, *(layer.keywords or {}).values()]
                ):
                    yield from _root_definitions(value, depth + 1)
            continue
        if type(layer) is types.MethodType:
            if depth < 2:
                yield from _root_definitions(layer.__func__, depth + 1)
            # A class method is bound to its class (whose type is a metaclass).
            owner = layer.__self__
            layer = owner if issubclass(type(owner), type) else type(owner)
        if type(layer) is types.FunctionType:
            top = layer.__qualname__.partition(".")[0]
            # A lambda at the top of a script has no name to start from: the
            # globals its code reads instead.
            names = {top} if top.isidentifier() else _code_global_names(layer.__code__)
            yield layer.__globals__, names, layer, depth
        else:
            cls = layer if isinstance(layer, type) else type(layer)
            module = sys.modules.get(getattr(cls, "__module__", ""), None)
            namespace = _module_attr(module, "__dict__") or {}
            yield namespace, {cls.__qualname__.partition(".")[0]}, cls, depth


@functools.lru_cache(maxsize=64)
def _holds_python(file: str) -> bool:
    """Whether ``file`` is a program's source, under any name: ``study`` that
    starts with ``#!/usr/bin/env python``, not a ``.pyc`` or a notebook that
    ``%run`` runs."""
    import ast

    if file.endswith(".py"):
        return True
    try:
        ast.parse(Path(file).read_bytes())
    except (OSError, ValueError, SyntaxError, RecursionError, MemoryError):
        return False
    # Its JSON reads as Python where it holds no `null`, `true` or `false`.
    return not file.endswith(".ipynb")


def _runs_as_script(namespace: dict) -> bool:
    """Whether the file with these globals was run, not imported: as
    ``__main__``, or under a name that no import has for it
    (``runpy.run_path``'s ``<run_path>``, a name given to
    ``spec_from_file_location``), which a worker process cannot import either.

    Only the process that loaded the file can tell. A worker that got a function
    of it by value has globals with no ``__spec__`` at all, and the driver's entry
    of the file (`driver_script_entries`)."""
    import os

    name, file = namespace.get("__name__"), namespace.get("__file__")
    if not isinstance(name, str) or not isinstance(file, str):
        return False
    if name != "__main__":
        if "__spec__" not in namespace:
            return False
        # `run_path` leaves None, which an import never does.
        if namespace["__spec__"] is not None:
            found = _find_file(name)
            if found and os.path.realpath(found) == os.path.realpath(file):
                return False
    return _holds_python(file)


def _definition_kind(namespace: dict) -> str | None:
    """What a function or class with these globals is defined in, as the keys
    of the record's entries say it: a driver ``script``, a ``notebook`` (no
    file), a project module's ``file``. None for foreign code (an installed
    package, a launcher's own ``__main__``), and where there are no globals."""
    name, file = namespace.get("__name__"), namespace.get("__file__")
    if not isinstance(name, str):
        return None
    if _runs_as_script(namespace):
        return None if _foreign_by_path(file, "__main__") else "script"
    if not isinstance(file, str):
        return "notebook"
    return None if _is_foreign_module(name, file) else "file"


def _own_name(identity) -> str:
    """The name a function or class was defined under: the decorated task's, for
    ``task.__mushin_task__``, which is @mushin.sweep's copy of it."""
    return identity.__qualname__.removesuffix(".__mushin_task__")


def _script_package(namespace: dict) -> str | None:
    """The package a script with these globals runs as part of (``python -m
    pkg.run``), which the key of its entry (``run (script)``) does not name."""
    package = namespace.get("__package__")
    return package if isinstance(package, str) and package else None


def _top_package(namespace: dict) -> str | None:
    """The top-level package of the module with these globals."""
    name = namespace.get("__name__")
    return name.partition(".")[0] if isinstance(name, str) else None


def _root_places(roots) -> dict[str, list]:
    """Where the code of the run's functions ``roots`` is defined, for
    `_moved_code`: ``{role: [[key, name, package], ...]}`` (`ROOT_ROLES`), for
    each function and class that one is, wraps or holds. ``key`` is that of the
    record's entry that covers it, ``name`` its own, and ``package`` the one that
    a script runs as part of (`_script_package`), else None. What a root is and
    wraps comes in that order; what it holds is sorted, since the arguments that
    a partial binds can be written in any order.

    Foreign code has a place, though no entry, where it is from the package of
    the root's innermost function: an installed function that becomes another,
    or none, is then seen, and a project that is installed and run from its
    checkout in turn is in one place. Other foreign code (a library's decorator,
    an activation function) has none, as a new version of a library can move it
    about, and mushin's own (the ``pre_task`` of a run without one) has none."""
    places: dict[str, list] = {}
    for role, root in zip(ROOT_ROLES, roots, strict=False):
        own: list = []
        held: list = []
        definitions = list(_root_definitions(root))
        own_tops = [_top_package(space) for space, _, _, d in definitions if not d]
        innermost = own_tops[-1] if own_tops else None
        for namespace, _, identity, depth in definitions:
            kind, name = _definition_kind(namespace), _own_name(identity)
            if kind is None:
                top = _top_package(namespace)
                if top in (None, "mushin") or top != innermost:
                    continue
                kind = "file"
            if kind == "script":
                where = Path(namespace["__file__"]).stem
            else:
                where = name if kind == "notebook" else namespace["__name__"]
            package = _script_package(namespace) if kind == "script" else None
            place = [f"{where} ({kind})", name, package]
            if place not in (*own, *held):
                (held if depth else own).append(place)
        if own or held:
            places[role] = own + sorted(held, key=str)
    return places


def _root_entries(root, seeds: list[str], scripts: dict, notebooks: dict):
    """Add what a root gives: the project modules to follow to ``seeds``, and,
    for a root defined in a driver script, its top-level name and itself to
    ``scripts[file] = (namespace, names, objects)``; for one defined where there
    is no file (a notebook), itself to ``notebooks[id(namespace)] = (namespace,
    [(name, root)])``. A partial's bound functions and classes, and a bound
    method's function and class, are roots too (`_root_definitions`)."""
    for namespace, tops, identity, _ in _root_definitions(root):
        kind = _definition_kind(namespace)
        if kind == "script":
            _, names, objects = scripts.setdefault(
                namespace["__file__"], (namespace, set(), [])
            )
            names |= tops
            objects.append(identity)
        elif kind == "notebook":
            seeds.extend(_namespace_modules(namespace))
            _, held = notebooks.setdefault(id(namespace), (namespace, []))
            held.append((_own_name(identity), identity))
        elif kind == "file":
            seeds.append(namespace["__name__"])


def _script_entry(file: str, namespace: dict, names, objects) -> tuple[str, list]:
    """``(digest, imports)`` for a driver script defining ``names``, as the
    file is now, after warning (once) when it changed since this process first
    recorded the same load of it (the same root ``objects``: running the
    script again makes new ones)."""
    digest, imports = _script_digest(Path(file), frozenset(names))
    key = ("script", file, frozenset(names))
    _warn_if_moved(key, file, tuple(objects), digest)
    return digest, imports


def _driver_modules() -> list[str]:
    """The project modules that this process's ``__main__`` script imports for
    their effect (`_imports_for_effect`). For a script that defines no root (it
    imports the task): one that does counts them in its digest."""
    import ast
    import sys

    namespace = _module_attr(sys.modules.get("__main__"), "__dict__") or {}
    file, package = namespace.get("__file__"), namespace.get("__package__")
    if (
        not isinstance(file, str)
        or not _holds_python(file)
        or _foreign_by_path(file, "__main__")
    ):
        return []
    tree = ast.parse(Path(file).read_bytes())
    pairs = _import_pairs(ast.Module(body=_imports_for_effect(tree), type_ignores=[]))
    package = package if isinstance(package, str) else None
    return _resolved(pairs, "__main__", False, package=package)


def driver_script_entries(roots, *, pre_task_code: str | None = None) -> dict:
    """The entries of the driver scripts the roots are defined in, taken in
    the driver when a run starts: ``{file: (digest, imports, package)}``, and
    for roots defined in a notebook ``{NOTEBOOK_ENTRIES: {key: digest},
    NOTEBOOK_MODULES: [module, ...], NOTEBOOK_LATER_MODULES: [module, ...]}``
    (``_notebook_record``; no script path can be those keys), where the
    driver script defines none of them ``{DRIVER_MODULES: [module, ...]}``
    (``_driver_modules``), and always ``{ROOT_PLACES: places}``
    (``_root_places``; ``roots`` are the task and ``pre_task``, which may be
    None; with ``pre_task_code``, the fingerprint of the latter's own code). A
    parallel worker runs the driver's pickled script functions, so the
    driver's view of the script is the one that runs; the runner ships these
    to every cell, so an edit to the script while the sweep runs is not
    mistaken for the code its cells ran, and a class of the script or the
    notebook is recorded, which a worker cannot find (`_root_definitions`).
    Empty when they cannot be taken."""
    # A kernel is one long process, and a resume is where a missed edit
    # costs: warn about the notebook record on every run. (Python's own
    # once-per-place memory does not hide the repeat: it is cleared whenever
    # the warning filters change, which a sweep's run does.)
    _NOTEBOOK_TRUNCATION_WARNED.clear()
    _NOTEBOOK_ANNOTATION_WARNED.clear()
    _NOTEBOOK_FAILURE_WARNED.clear()
    _CELL_SCAN_WARNED.clear()
    _HISTORY_WARNED.clear()
    _LATER_TRUNCATION_WARNED.clear()
    _MODULES_UNRECORDED_WARNED.clear()
    _TARGET_UNRECORDED_WARNED.clear()
    try:
        seeds: list[str] = []
        scripts: dict = {}
        notebooks: dict = {}
        for root in roots:
            if root is not None:
                _root_entries(root, seeds, scripts, notebooks)
        places: dict = _root_places(roots)
        if pre_task_code is not None:
            places[PRE_TASK_CODE] = pre_task_code
        out: dict = {ROOT_PLACES: places}
        packaged = []
        for file, (namespace, names, objects) in scripts.items():
            digest, imports = _script_entry(file, namespace, names, objects)
            package = _script_package(namespace)
            out[file] = (digest, imports, package)
            if package:
                packaged.append(f"{package}.{Path(file).stem}")
        # A worker that runs in another directory may not find these.
        if folders := _plain_folders(packaged):
            places[FOLDERS] = folders
        if notebooks:
            # A worker gets notebook code by value, without its cells' text:
            # the driver's entries are what its cells record.
            (
                out[NOTEBOOK_ENTRIES],
                out[NOTEBOOK_MODULES],
                out[NOTEBOOK_LATER_MODULES],
            ) = _notebook_record(notebooks)
        if not scripts and (modules := _driver_modules()):
            out[DRIVER_MODULES] = modules
        return out
    except Exception as error:  # noqa: BLE001 - each cell takes its own, as warned here
        warn_best_effort(
            "resume/cache_dir: the driver's record of the script or notebook "
            f"code this task reaches could not be taken ({_error_kind(error)}), "
            "so each cell records that code as its own process reads it: a "
            "worker records the script as it is on disk when the worker starts "
            "(an edit while the sweep runs is recorded as the code its cells "
            "ran), and a notebook's code not at all, nor where the code is "
            "defined; use a fresh working_dir after editing or moving it.",
            stacklevel=3,
        )
        return {}


def _plain_folders(modules) -> list[str]:
    """The packages that the project modules ``modules`` are in, at any depth,
    which are folders without an ``__init__.py``. Such a package has no entry, and
    nor has one whose file the record left out (a bound, a file that cannot be
    read) or that this process cannot find (a worker in another directory), so
    only this tells that it has gained one since (`_moved_code`)."""
    packages = {
        ".".join(parts[:depth])
        for parts in (module.split(".") for module in modules)
        for depth in range(1, len(parts))
    }
    return sorted(package for package in packages if _locate(package)[1])


def _script_entries(
    scripts: dict, code: dict[str, str], seeds: list[str], given: dict
) -> list[str]:
    """The entry for each driver script a root or a target is defined in, and the
    project modules its counted code imports: every one the driver took
    (``given``), also where this process, a worker, cannot tell that a root is
    from there, else this process's own. Returns the names, as modules, of those
    that run as part of a package."""
    taken = {file: entry for file, entry in given.items() if type(entry) is tuple}
    for file, (namespace, names, objects) in scripts.items():
        if file not in taken:
            digest, imports = _script_entry(file, namespace, names, objects)
            taken[file] = (digest, imports, _script_package(namespace))
    modules = []
    for file, (digest, imports, package) in taken.items():
        code[f"{Path(file).stem} (script)"] = digest
        if package:
            # `python -m pkg.run` runs `pkg/__init__.py` before the script.
            seeds.append(package)
            modules.append(f"{package}.{Path(file).stem}")
        seeds.extend(_resolved(imports, "__main__", False, package=package))
    return modules


def _target_entries(path: str, seeds: list[str], scripts: dict) -> None:
    """A ``_target_`` string's class or function: its module, found without
    importing it, to follow; one in the driver script (``__main__``), the
    script, read from this process's ``__main__`` (only this process can
    instantiate it). Foreign code gives no entry."""
    import sys

    parts = path.split(".")
    if parts[0] == "__main__":
        main = sys.modules.get("__main__")
        namespace = _module_attr(main, "__dict__") or {}
        file = namespace.get("__file__")
        if (
            len(parts) > 1
            and isinstance(file, str)
            and _holds_python(file)
            and not _foreign_by_path(file, "__main__")
        ):
            _, names, objects = scripts.setdefault(file, (namespace, set(), []))
            names.add(parts[1])
            objects.append(namespace.get(parts[1]))
        return
    # Not judged by name first: a module not imported yet would be, and a
    # checkout's `utils` would read as an installed one. _file_entries
    # decides by the file it finds.
    for i in range(len(parts) - 1, 0, -1):
        module = ".".join(parts[:i])
        if _find_file(module) is not None:
            seeds.append(module)
            return


def _config_targets(cfg) -> list[str]:
    """Every ``_target_`` string in a cell's config, at any depth: a config,
    or one already resolved by ``resolved_config``. An unresolvable config
    has none."""
    data = resolved_config(cfg)
    if isinstance(data, Unresolved):
        return []
    found: list[str] = []
    pending = [data]
    while pending:
        item = pending.pop()
        if isinstance(item, dict):
            target = item.get("_target_")
            if isinstance(target, str) and target not in found:
                found.append(target)
            # hydra-zen routes a project object through its own functions:
            # just(Cls) is get_obj with `path`, builds(..., zen_meta=...) is
            # zen_processing with `_zen_target`.
            for extra in (
                item.get("_zen_target"),
                item.get("path") if target == "hydra_zen.funcs.get_obj" else None,
            ):
                if isinstance(extra, str) and extra not in found:
                    found.append(extra)
            pending.extend(item.values())
        elif isinstance(item, (list, tuple)):
            pending.extend(item)
    return sorted(found)


#: Warned once per process each: a record cut short by its bounds, and one
#: that could not be taken.
_TRUNCATION_WARNED: list = []
_FAILURE_WARNED: list = []


def _record(roots, targets=(), scripts_given=None) -> dict:
    """The record for ``roots`` (functions, partials, classes) and ``_target_``
    strings ``targets``, with the driver's script entries ``scripts_given``
    (see ``driver_script_entries``; None where this process is the driver);
    raises when it cannot be taken.

    ``places`` says where the roots are defined (`_root_places`), and which
    packages are `FOLDERS`. Only the driver can tell the first: where its entries
    do not say (they could not be taken, or an earlier mushin's driver pickled the
    runner), the record has no places, as that mushin's had none."""
    import sys

    code: dict[str, str] = {}
    seeds: list[str] = []
    scripts: dict = {}
    notebooks: dict = {}
    given = scripts_given or {}
    for root in roots:
        if root is not None:
            _root_entries(root, seeds, scripts, notebooks)
    for target in targets:
        _target_entries(target, seeds, scripts)
    packaged = _script_entries(scripts, code, seeds, given)
    if notebooks or NOTEBOOK_ENTRIES in given:
        notebook = given.get(NOTEBOOK_ENTRIES)
        modules, later = given.get(NOTEBOOK_MODULES), given.get(NOTEBOOK_LATER_MODULES)
        if type(notebook) is not dict:
            notebook, modules, later = _notebook_record(notebooks)
        # A driver from before a key was shipped (a runner pickled by an
        # earlier version) took none; its entries still count.
        modules = modules if type(modules) is list else []
        later = later if type(later) is list else []
        code.update(notebook)
        # First, so a record cut by _FILES_MAX starts from what the task's own
        # code names (depth first: the first one's imports come before the
        # second one).
        seeds[:0] = modules
    else:
        later = []
    driver = given.get(DRIVER_MODULES)
    seeds += driver if type(driver) is list else []
    # Two passes: the first is main's seeds in main's order, so it keeps what
    # main's record kept; the second, with what is left of the bound, what
    # only this record reads (the notebook's later modules).
    seen: set[str] = set()
    entries, cut = _file_entries(seeds, seen)
    code.update(entries)
    later_entries, later_cut = _file_entries(later, seen, _FILES_MAX - len(entries))
    code.update(later_entries)
    if cut and not _TRUNCATION_WARNED:
        _TRUNCATION_WARNED.append(True)
        warn_best_effort(
            "resume/cache_dir: the task's code imports more project files than "
            "the fingerprint covers, so edits past that point are not compared; "
            "use a fresh working_dir after a large refactor.",
            stacklevel=3,
        )
    elif later_cut and not cut and not _LATER_TRUNCATION_WARNED:
        _LATER_TRUNCATION_WARNED.append(True)
        warn_best_effort(
            "resume/cache_dir: the project modules the notebook's cells import, "
            "and those its code reaches through a default, a rebinding or a lazy "
            "import, reach more files than the fingerprint covers, so an edit past "
            "that point may go unnoticed; use a fresh working_dir after editing one.",
            stacklevel=3,
        )
    record: dict = {
        "python": f"{sys.version_info[0]}.{sys.version_info[1]}",
        "code": code,
    }
    places = _root_places(roots) if scripts_given is None else given.get(ROOT_PLACES)
    if isinstance(places, dict):
        files = [k.removesuffix(" (file)") for k in code if k.endswith(" (file)")]
        found = _plain_folders([*packaged, *files])
        folders = sorted({*found, *places.get(FOLDERS, [])})
        record["places"] = {**places, FOLDERS: folders} if folders else places
    return record


def project_fingerprints(fn, *more, scripts=None) -> dict | None:
    """What the project code a task can run looks like now, as recorded in
    each cell's status sidecar: ``{"python": "3.11", "code": {key: hash},
    "places": {role: [[key, name, package], ...]}}``, the last saying where the
    task and ``pre_task`` are defined (`_root_places`).

    Every project file the task's module imports, directly or through other
    project files, at any depth (imports inside functions included), and the
    ``__init__.py`` of each package those modules are in (it runs first), is
    an entry ``"<module> (file)"``, hashed as its syntax tree without its main
    block and docstrings: an edit anywhere in such a file is a change, and a
    comment, a docstring or formatting is not. A task defined in the driver
    script gives ``"<script> (script)"``, what the task's definition reads in
    the script (see ``_script_digest``), and the project files that imports.
    Files are read as they are now; one that changed since this process
    first recorded that load of it warns, since unless it was reloaded the
    old code still runs. ``more`` adds roots taken
    the same way (``pre_task``), and
    ``scripts`` the driver's script entries; the config's ``_target_``\\ s are
    added per cell (``cell_project_record``). A partial task's bound
    arguments are compared by its code fingerprint (`code_identity`), not
    here; the modules of the functions and classes it binds are followed.

    A root defined where there is no file (a notebook) gives ``"<name>
    (notebook)"`` for each function or class defined in its cells that its
    code reaches by name, by its definition (see ``_notebook_entries``), and
    the project modules of the objects its namespace holds, those its
    reached definitions name (``pkg.sub.f`` after ``import pkg.sub``, an
    import inside a function; see ``_unit_reading``), and every one its
    kept cells import (``_kept_cell_reading``); the driver takes the
    notebook entries and those modules when the run starts and ships them in
    ``scripts``.

    Not covered: the standard library, mushin, installed packages other than
    editable ones (a dependency upgrade is provenance's job), data files, the
    environment, a notebook's values and the functions reached only through a
    container, a closure or a default, a ``_target_`` defined in a notebook,
    and code reached only through a
    string that is not a ``_target_`` of the config. None when the record cannot be taken (with a
    warning, once); a resume then does not compare, and ``cache_dir`` is not
    used."""
    try:
        return _record((fn, *more), (), scripts)
    except Exception:  # noqa: BLE001 - a best-effort guard never fails the sweep
        if not _FAILURE_WARNED:
            _FAILURE_WARNED.append(True)
            warn_best_effort(
                "resume/cache_dir: the project code this task uses could not be "
                "fingerprinted, so a resume does not compare it and cache_dir is not "
                "used; use a fresh working_dir after editing it.",
                stacklevel=3,
            )
        return None


#: The roots' record per run token, in this process: a parallel worker takes
#: it once per run however many cells it runs. Bounded, since a reused worker
#: process (loky keeps them across run() calls) sees many runs.
_ROOT_RECORDS: dict[str, dict | None] = {}
_ROOT_RECORDS_MAX = 64


#: Each ``_target_``'s entries, places and folders per (run token, target), in this
#: process: every cell of a sweep that names the same classes shares them.
#: Bounded like the roots' records.
_TARGET_RECORDS: dict[tuple[str, str], tuple[dict, list, list]] = {}
_TARGET_RECORDS_MAX = 4096


def cell_project_record(token: str, roots, with_body, cfg, scripts=None):
    """The project-code record of one cell, taken in the process that runs it:
    the roots' record (``roots`` and ``with_body`` alike, cached per process
    for the run ``token``) plus the entries of this cell's config
    ``_target_``\\ s, which can differ from cell to cell (a swept model class).
    ``cfg`` may be the config already resolved by ``resolved_config``.
    ``scripts`` are the driver's script entries (``driver_script_entries``).
    A target in the driver script gets its own key, ``"<script>:<name>
    (script)"``, so it never replaces the roots' entry for that script, and its
    place (as `_root_places` has them, under `TARGET_ROLE`)."""
    import sys

    if token in _ROOT_RECORDS:
        base = _ROOT_RECORDS[token]
    else:
        all_roots = (*roots, *with_body)
        base = project_fingerprints(*all_roots, scripts=scripts) if roots else None
        while len(_ROOT_RECORDS) >= _ROOT_RECORDS_MAX:
            _ROOT_RECORDS.pop(next(iter(_ROOT_RECORDS)))
        _ROOT_RECORDS[token] = base
    if base is None:
        return None
    targets = _config_targets(cfg) if cfg is not None else []
    if not targets:
        return base
    code, placed, folders = dict(base["code"]), [], set()
    for target in targets:
        taken = _TARGET_RECORDS.get((token, target))
        if taken is None:
            entries: dict = {}
            theirs: list = []
            plain: list = []
            try:
                record = _record((), [target])
                plain = record["places"].get(FOLDERS, [])
                parts = target.split(".")
                for key, v in record["code"].items():
                    k = key
                    if k.endswith(" (script)") and len(parts) > 1:
                        k = k.replace(" (script)", f":{parts[1]} (script)")
                    # Only what the roots' record lacks, by the key as it is
                    # written: a file both reach keeps the digest the run
                    # took (a target first named after an edit would read
                    # the edited file while the old code runs), and the entry
                    # holds no second copy of the roots'.
                    if k not in base["code"]:
                        entries[k] = v
                        if k != key:
                            main = _module_attr(sys.modules["__main__"], "__dict__")
                            theirs.append([k, parts[1], _script_package(main)])
            except Exception as error:  # noqa: BLE001 - the roots' record stands; warned
                entries, theirs, plain = {}, [], []
                _warn_target_unrecorded(target, error)
            while len(_TARGET_RECORDS) >= _TARGET_RECORDS_MAX:
                _TARGET_RECORDS.pop(next(iter(_TARGET_RECORDS)))
            taken = _TARGET_RECORDS[(token, target)] = (entries, theirs, plain)
        code.update(taken[0])
        placed += taken[1]
        folders.update(taken[2])
    record = {**base, "code": code}
    if "places" in base:
        folders.update(base["places"].get(FOLDERS, []))
        more = {TARGET_ROLE: placed, FOLDERS: sorted(folders)}
        record["places"] = base["places"] | {k: v for k, v in more.items() if v}
    return record


#: The ``_target_`` strings `cell_project_record` warned it could not
#: record, in this process: each is warned once (its empty entries are cached
#: for the run, so its other cells do not try again).
_TARGET_UNRECORDED_WARNED: list = []


def _warn_target_unrecorded(target: str, error: BaseException) -> None:
    """Warn, once per target in a process, that the code of a config's
    ``_target_`` could not be recorded: an edit to it then neither re-runs a
    resumed cell nor misses ``cache_dir``. The roots' entries still count."""
    if target in _TARGET_UNRECORDED_WARNED:
        return
    _TARGET_UNRECORDED_WARNED.append(target)
    warn_best_effort(
        f"resume/cache_dir: the code of the config's _target_ {target!r} could "
        f"not be fingerprinted ({_error_kind(error)}), so an edit to it does not "
        "invalidate a resume or a cache_dir entry; use a fresh working_dir after "
        "editing it.",
        stacklevel=4,
    )


def merge_project_records(prior, current):
    """The record to keep for a cell reused under ``current``. A cell keeps its
    prior record when it has one: only the keys both records share were
    compared, so writing keys only ``current`` has would declare the cell
    computed by code it was never checked against (a module imported lazily
    in one process only). A cell with no record (written before the field)
    takes the current one, the code its result is accepted under from now
    on: a later resume under other code runs it rather than reuse it
    unchecked again. The resume warns that it took it on (`_reuse`). So does
    a record with no places (mushin 0.23.4 and earlier) take the current ones,
    without a word: `_moved_code` found the code where that record has it, and
    the next move is then seen whole."""
    if not isinstance(prior, dict) or not isinstance(prior.get("code"), dict):
        return current if current is not None else prior
    places = current.get("places") if isinstance(current, dict) else None
    if isinstance(prior.get("places"), dict) or not isinstance(places, dict):
        return prior
    return {**prior, "places": places}


def joined_project_records(prior, current):
    """``current`` with the entries only ``prior`` has: the record of a cell
    whose checkpoints were written under either (`write_cell_status`), in the
    places of ``current``, which `_moved_code` found to be ``prior``'s too, or in
    ``prior``'s where ``current`` says none. The one that is a record, when the
    other is none."""
    records = [
        r
        for r in (prior, current)
        if isinstance(r, dict) and isinstance(r.get("code"), dict)
    ]
    if len(records) < 2:
        return records[0] if records else current
    return {**prior, **current, "code": {**prior["code"], **current["code"]}}


def compared_places(record: dict) -> dict[str, list] | None:
    """The places of ``record`` that `_moved_code` compares as such: all but
    `FOLDERS`, whose change shows in the entries. None where it says none."""
    places = record.get("places")
    if not isinstance(places, dict):
        return None
    return {role: held for role, held in places.items() if role != FOLDERS}


def _placed(record: dict, role: str, package: bool = True) -> list[tuple[str, str]]:
    """The places ``record`` has for ``role`` (`_root_places`), each as
    ``(entry, name)``, the entry's key with the ``package`` a script runs as part
    of: ``pkg.run (script)``. What a damaged record holds in place of one is none."""
    places = record.get("places")
    held = places.get(role) if isinstance(places, dict) else None
    return [
        (f"{p[2]}.{p[0]}" if package and p[2] else f"{p[0]}", f"{p[1]}")
        for p in (held if isinstance(held, list) else [])
        if isinstance(p, list) and len(p) == 3
    ]


def _moved(old: list, new: list) -> str | None:
    """What a warning says of the entries ``old``, whose place ``new`` took."""
    gone = ", ".join(x for x in dict.fromkeys(old) if x not in new)
    came = ", ".join(x for x in dict.fromkeys(new) if x not in old)
    if gone and came:
        return f"{gone}, now {came}"
    if came:
        return f"{came}, which the cell's record does not name"
    return f"{gone}, no longer where the run's functions are" if gone else None


@functools.cache
def _no_code() -> str:
    """The digest of a file that holds no code."""
    import ast

    return _short_hash(_canonical_dump(ast.Module(body=[], type_ignores=[])).encode())


def _changed_folders(prior: dict, current: dict) -> list[str]:
    """What `_moved_code` says of the packages that gained or lost their
    ``__init__.py`` between the two records: one that is a plain folder in either
    (`_plain_folders`) and has an entry in the other. Importing what is in it runs
    that file, or ran it. One without code is as good as none."""
    empty = _no_code()
    changed = []
    for one, other, says in (
        (prior, current, "which the cell's record does not name"),
        (current, prior, "which is no longer there"),
    ):
        places = one.get("places")
        folders = places.get(FOLDERS) if isinstance(places, dict) else None
        for folder in folders if isinstance(folders, list) else []:
            entry = f"{folder} (file)"
            if other["code"].get(entry, empty) != empty:
                changed.append(f"{entry}, {says}")
    return changed


def _unrecorded(prior: dict, current: dict) -> list[str]:
    """The entries of the run's functions that ``current`` has and ``prior`` has
    not: the process that computed the cell could not read that code (a
    notebook's `%%time` cell, a program whose name does not end in ``.py``, a
    module that only the driver finds), so its place says nothing of an edit."""
    return sorted(
        {
            place[0]
            for role in ROOT_ROLES
            for place in current["places"].get(role, [])
            if place[0] in current["code"] and place[0] not in prior["code"]
        }
    )


def _swapped_files(prior: dict, current: dict) -> list[str]:
    """The project files that one record names and the other does not, where each
    names one: a file took another's place under code that reads the same
    (``try: from fast import K``, whose ``except ImportError:`` took ``slow``).
    A change unless none of them holds code.

    Files only new, or only gone, can be modules that one process alone finds, or
    that an earlier mushin did not record. And only where the driver script
    defines some of what the cell runs, whose digest then covers what the script
    imports: else the record also has what the program imports for its effect
    (`_driver_modules`), and two programs that share a task module would compute
    each other's cells again in turn."""
    if not any(k.endswith(" (script)") for k in current["code"]):
        return []
    had, now = (
        {k for k in each["code"] if k.endswith(" (file)")} for each in (prior, current)
    )
    went, came = sorted(had - now), sorted(now - had)
    digests = [prior["code"][k] for k in went] + [current["code"][k] for k in came]
    if not went or not came or {*digests} == {_no_code()}:
        return []
    return [f"{', '.join(went)}, now {', '.join(came)}"]


def _moved_since_unplaced(prior: dict, current: dict) -> list[str]:
    """`_moved_code` where the cell's record says no places (mushin 0.23.4 and
    earlier): by the entries that it has. Where this finds no change, nor does the
    next resume, for which the record has taken on the places of ``current``
    (`merge_project_records`).

    The code is where it was if the record names its entry, unless the record
    is of code in a script or a notebook and none of this run's is in one. The
    upgrade alone is no reason to run a cell again, so what such a record cannot
    tell is left: a function moved to a module that its cells already used, a
    ``pre_task`` that became another of its file, and a script run as part of
    another package where neither package has an ``__init__.py``.

    Some records have no entry of code that did not move, as a worker process
    could not find it: a class of the script or notebook that the function is an
    object or a method of, or that a partial binds, and the package of a script
    whose worker ran in another directory. An edit to that code went unnoticed.
    Its cells run again once, and the new record has it."""
    held, code = prior["code"], current["code"]
    ran, runs = (
        {k for k in each if k.endswith((" (script)", " (notebook)")) and ":" not in k}
        for each in (held, code)
    )
    places = [
        place
        for role in ROOT_ROLES
        for place in current["places"].get(role, [])
        if place[0] in code
    ]
    new = {key for key, _, _ in places}
    old = {k for k in held if k in new}
    if not runs:
        # Else `old` has what the record names of it: a notebook's entries are
        # its helpers' too, and a failed cell's record can name the scripts of
        # two attempts (`joined_project_records`).
        old |= ran
    says = _moved(sorted(old), sorted(new))
    if says:
        return [says]
    # A script that was run as part of another package, or of none, which no entry
    # of its own names: that package's always was recorded.
    packages = {f"{package} (file)" for _, _, package in places}
    return _swapped_files(prior, current) or [
        f"{entry}, which the cell's record does not name"
        for entry in sorted(packages & code.keys() - held.keys())
    ]


def _moved_code(prior: dict, current: dict) -> list[str]:
    """What of the code ``current`` records is not in the place ``prior`` has
    it in: the task, ``pre_task`` and what either wraps or a partial binds (a
    file that got a new name, a function moved to another file, a script that is
    imported now or the reverse, or that is run as part of another package or of
    none), a ``_target_`` class of the driver script under a new script name, and a
    package that gained or lost its ``__init__.py`` (`_changed_folders`).

    An entry names its file, so what moved is under no name both records have,
    and a digest cannot tell whether it computes the same. A script's covers
    only what the task reads in it, and a module's the whole file, which an
    import runs, in each worker process too, where a script's own lines run in
    the driver alone; and a new place can run a package's ``__init__.py``, or
    another ``if __name__ == "__main__":`` block. mushin 0.23.3 and 0.23.4
    compared the digests anyway, by rules that missed an edit in each review
    they had. So a move is a change, whatever the files hold. A place is a name
    and not a path: the whole project can be somewhere else (another checkout, a
    cluster's copy), and a file under the name it had is compared by that name.

    The places are compared for each of the run's functions: a ``pre_task`` in
    the task's own file is not in the entries' names, and two functions that
    traded files have the entries they had. Code that is in its place and that
    the cell's record has no entry of is a change too (`_unrecorded`), and so are
    files that took others' place under it (`_swapped_files`). A record from
    mushin 0.23.4 or earlier says no places (`_moved_since_unplaced`)."""
    if not isinstance(current.get("places"), dict):
        return []
    unplaced = not isinstance(prior.get("places"), dict)
    if unplaced:
        changed = _moved_since_unplaced(prior, current)
        targets = [(k, k.partition(":")[2].split(" ")[0]) for k in prior["code"]]
    else:
        changed = []
        targets = _placed(prior, TARGET_ROLE)
        for role in ROOT_ROLES:
            old, new = _placed(prior, role), _placed(current, role)
            if old == new:
                continue
            says = (
                _moved([entry for entry, _ in old], [entry for entry, _ in new])
                or _moved(*([f"{n} in {e}" for e, n in each] for each in (old, new)))
                or "its functions, now wrapped in another order"
            )
            changed.append(says if role == "task" else f"{role}: {says}")
        if not changed and prior["places"].get(PRE_TASK_CODE) != (
            current["places"].get(PRE_TASK_CODE)
        ):
            changed.append("pre_task, or a value it is given")
        if not changed:
            changed = [
                f"{entry}, which the cell's record does not name"
                for entry in _unrecorded(prior, current)
            ] or _swapped_files(prior, current)
    changed += _changed_folders(prior, current)
    # A `_target_` only counts where both records have one of its name: a
    # worker process cannot read the driver script's.
    for entry, name in _placed(current, TARGET_ROLE, package=not unplaced):
        others = sorted(had for had, of in targets if of == name)
        if others and entry not in others:
            changed.append(f"{', '.join(others)}, now {entry}")
    return changed


def changed_project_code(prior, current) -> list[str] | None:
    """The keys whose hashes differ between two ``project_fingerprints``
    records, compared on the keys both have (a key one run has and the other
    lacks is not an edit: a module imported lazily in one process only), and
    the places that differ (`_moved_code`). File
    digests read alike on every supported Python (syntax trees, not
    bytecode), so records from two versions compare too; one that mushin
    0.22.1 or earlier took on Python 3.12.0 to 3.12.4, of a file holding an
    f-string whose format spec holds a field (``f"{x:<{w}}"``), was of
    another dump (`_canonical_dump`), so a resume of its cells re-runs them
    once, naming the file. A script entry does
    too, but for one where a generic definition's text annotation names its
    own type parameter and a module binding shares that name: it differs
    between 3.12.0-3.12.4 and later (``_OWN_TYPE_PARAMS_RESOLVE``), so a
    resume across that upgrade re-runs its cells once. So does one where a
    counted function's local annotation names a module binding
    (``y: T = a``): 3.11 to 3.13's symbol table lists the name as read,
    3.14's does not. None when either is
    missing or malformed (a sidecar from before the field)."""
    if not isinstance(prior, dict) or not isinstance(current, dict):
        return None
    a, b = prior.get("code"), current.get("code")
    if not isinstance(a, dict) or not isinstance(b, dict):
        return None
    edited = (k for k in a.keys() & b.keys() if a[k] != b[k])
    return sorted({*edited, *_moved_code(prior, current)})


def same_cell(record_combo: Any, combo: Any) -> bool:
    """Whether a record's combo is the live ``combo``'s: the two as a record
    stores them (`combo_text`) are equal. ``==`` on the values took a swept
    NaN for a swept None (both stored null) and True for 1. A combo that
    cannot be stored is no cell's (#355)."""
    from ._sweep_io import combo_text

    if not isinstance(record_combo, dict):
        return False
    try:
        return combo_text(record_combo) == combo_text(combo)
    except Exception:  # noqa: BLE001 - e.g. a value whose str() raises
        return False


def read_cell_status(cell_dir) -> dict | None:
    """Read a cell status sidecar; a missing/corrupt/wrong-shape one reads as
    None (so callers degrade rather than crash on `.get`)."""
    p = Path(cell_dir) / STATUS_FILE
    if not p.exists():
        return None
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except (ValueError, OSError, RecursionError):
        # ValueError covers JSONDecodeError, a non-UTF-8 file and an integer
        # past Python's digit limit; RecursionError a file nested too deep. All
        # read as a corrupt sidecar: a sweep dir may come from elsewhere.
        return None
    if not isinstance(data, dict):
        return None
    if isinstance(data.get("combo"), dict):
        # A swept NaN or inf is stored tagged: read each value back as it was
        # swept, so the combo keys as the live one does (#355). A combo
        # nested too deep to restore keeps its stored form.
        from ._sweep_io import restore_combo_value

        try:
            data["combo"] = {
                k: restore_combo_value(v) for k, v in data["combo"].items()
            }
        except RecursionError:
            pass
    return data


def discover_last_ckpt(cell_dir, *, mark: Any = _UNREAD) -> Path | None:
    """Best-effort: the checkpoint a resuming task should load. Prefers an exact
    ``last.ckpt``; otherwise the most-recently-modified ``*.ckpt`` in ``cell_dir``.
    Returns None if there is none. A checkpoint the cell's record marks as
    another cell's (``foreign_ckpts``: there when this cell took the dir
    over, and no newer since) is never one (#355), nor one ``mark`` marks,
    when given in place of the record's (`resume_context_and_mark`)."""
    d = Path(cell_dir)
    if mark is _UNREAD:
        mark = (read_cell_status(d) or {}).get("foreign_ckpts")

    def own(path: Path) -> bool:
        if not _is_mark(mark) or path.name.lower() not in mark["names"]:
            return True
        try:
            return path.stat().st_mtime_ns > mark["until_ns"]
        except OSError:
            return False

    exact = d / "last.ckpt"
    if exact.exists() and own(exact):
        return exact
    ckpts = [p for p in d.glob("*.ckpt") if p.is_file() and own(p)]
    if not ckpts:
        return None
    return max(ckpts, key=lambda p: p.stat().st_mtime)


_CURRENT_RESUME: contextvars.ContextVar[ResumeContext | None] = contextvars.ContextVar(
    "mushin_current_resume", default=None
)


def current_resume() -> ResumeContext | None:
    """The ResumeContext for the cell currently executing, or None."""
    return _CURRENT_RESUME.get()


def attempt_of(value: Any) -> int:
    """A record's ``attempt`` as `write_cell_status` writes it, a
    non-negative int (not a bool), else 0: no attempt counted. Every other
    value a valid-JSON record can hold (missing, null, ``"3"``, ``2.5``, a
    number past a float's range, which reads as inf) degrades to that,
    rather than raising where the record is read (inside the task wrapper,
    or the launcher's recording of a dead job), or being read as a count it
    is not (``true`` as 1, ``"3"`` as 3)."""
    if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
        return value
    return 0


def restart_count() -> int:
    """How often the scheduler has restarted this job: ``SLURM_RESTART_COUNT``
    (a requeue keeps the job's id), else 0. Raises ValueError when the
    variable is set but is not an integer >= 0: the attempt it names would
    be unknown."""
    import os

    raw = os.environ.get("SLURM_RESTART_COUNT")
    if raw is None:
        return 0
    try:
        count = int(raw)
    except ValueError:
        count = -1
    if count < 0:
        raise ValueError(
            f"SLURM_RESTART_COUNT={raw!r} is not a restart count (an integer >= 0)"
        )
    return count


def attempt_identity(
    *, run_id: str | None, job_id: str | None, job_num: Any, choices: Any
) -> dict[str, Any] | None:
    """What names the attempt a task of a job runs, as its records hold it:
    the run, the job (the scheduler's id), the cell's job number (recorded
    only beside its choices, `_records_job_fields`, so None where the record
    holds none) and the scheduler's restart count (`restart_count`). None
    when the run or the job has no id: an attempt that cannot be named."""
    if run_id is None or job_id is None:
        return None
    return {
        "run_id": run_id,
        "job_id": job_id,
        "job_num": job_num if _records_job_fields(job_num, choices) else None,
        "restart": restart_count(),
    }


def _of_attempt(record: dict, identity: dict) -> bool:
    """Whether ``record`` is a record of the attempt ``identity`` names."""
    return (
        record.get("run_id") == identity["run_id"]
        and record.get("job_id") == identity["job_id"]
        and record.get("job_num") == identity["job_num"]
        and attempt_of(record.get("restart")) == identity["restart"]
    )


#: How long a task of a job of several, other than its first, waits for the
#: first task's record of their attempt (`build_resume_context`), in
#: seconds. The tasks start together, and the first writes the record before
#: its ``pre_task``, so this bounds only a first task slow to reach the cell
#: (a node slow to start it, a shared filesystem slow to show its write) or
#: one that failed before it.
ADOPT_WAIT_SECONDS = 600.0


def _pause(seconds: float) -> None:
    """Sleep between two reads of a cell's record (`_record_of_attempt`)."""
    time.sleep(seconds)


def _record_of_attempt(cell_dir: Path, identity: dict[str, Any]) -> dict:
    """The record of the attempt ``identity`` names in ``cell_dir``, once the
    attempt's first task has written it, read again until it is there for
    `ADOPT_WAIT_SECONDS`. Raises TimeoutError, naming the record, when it is
    not there by then: this task cannot take the context the first decided."""
    deadline = time.monotonic() + ADOPT_WAIT_SECONDS
    pause = 0.05
    while True:
        record = read_cell_status(cell_dir)
        if record is not None and _of_attempt(record, identity):
            return record
        if time.monotonic() >= deadline:
            raise TimeoutError(
                f"{cell_dir / STATUS_FILE}: the first task of this job (global "
                "rank 0) has not recorded the resume context it decided for "
                f"this attempt within {ADOPT_WAIT_SECONDS:g} s, so this task "
                "cannot take the same one; the first task's log says whether "
                "it failed before it reached the cell."
            )
        _pause(pause)
        pause = min(pause * 2, 1.0)


def build_resume_context(
    cell_dir,
    combo: dict[str, Any],
    *,
    adopt: dict[str, Any] | None = None,
    fingerprint: tuple[Any, Any, Any, Any] | None = None,
) -> ResumeContext:
    """Compute the ResumeContext for a cell about to (re-)execute in ``cell_dir``.

    Combo-match guard: a prior status sidecar is honored ONLY if its recorded
    combo equals ``combo``, so a cell that takes over a dir another cell used
    is not resumed from that cell's record. Its checkpoints stay in the dir,
    though, and once this cell's own record has replaced the other's, a later
    attempt of this cell can be handed them (#355). (Resume is only meaningful
    for a workflow that records a non-degenerate per-cell combo; an empty
    combo cannot distinguish cells.)

    ``adopt`` is, for a task of a job of several other than its first, the
    attempt's identity (`attempt_identity`). The first task decides the
    attempt's context and records it, with 'running', before its
    ``pre_task``; such a task waits for that record (`_record_of_attempt`)
    and takes its ``attempt``, ``is_resume`` and ``last_ckpt`` as they are
    (a 'completed' one too: it is still this attempt's, never a prior one),
    so every task of the job gets one context. It does not decide from the
    prior record itself: a task that decided before the first task's record
    was written decided over the record that one replaces, and could be
    handed a checkpoint the first task's record marks foreign (#391), or
    take an attempt or ``is_resume`` the first task did not. Raises
    TimeoutError when the record does not come, and ValueError or
    FileNotFoundError when it lacks the context or names a checkpoint that
    is not there: the tasks would then resume from different points.

    ``fingerprint`` is the ``(run_id, config_hash, code_hash, code_deps)`` of
    the record the attempt writes. Given, a checkpoint is looked for as that
    record will mark the dir's (`_foreign_mark`), not as the record it
    replaces marked them: the task takes its context before it writes its
    record, and looks for the checkpoint again after ``pre_task``, once its
    record is there, so both looks must allow what that record allows. Over
    a record of another config, or one this run cannot show is of its config
    and code (`_same_fingerprint`), a look as the old record marked the
    dir found a checkpoint the new record marks foreign (#391). A task that
    adopts its first task's context does not use it."""
    return resume_context_and_mark(
        cell_dir, combo, adopt=adopt, fingerprint=fingerprint
    )[0]


def resume_context_and_mark(
    cell_dir,
    combo: dict[str, Any],
    *,
    adopt: dict[str, Any] | None = None,
    fingerprint: tuple[Any, Any, Any, Any] | None = None,
) -> tuple[ResumeContext, Any]:
    """`build_resume_context`, and the foreign mark its ``last_ckpt`` was
    found under, for `discover_last_ckpt` to look again as it looked then
    (the runner looks again after ``pre_task``, which may stage a
    checkpoint): the mark of the record this task decided from, or, for a
    task that adopts its first task's context, of that task's record."""
    cell_dir = Path(cell_dir)
    if adopt is not None:
        record = _record_of_attempt(cell_dir, adopt)
        return _adopted_context(cell_dir, record), record.get("foreign_ckpts")
    prior = read_cell_status(cell_dir)
    if fingerprint is None:
        mark = (prior or {}).get("foreign_ckpts")
    else:
        mark = _foreign_mark(cell_dir, combo, *fingerprint, prior=prior)
    matches = prior is not None and same_cell(prior.get("combo"), combo)
    last = discover_last_ckpt(cell_dir, mark=mark) if matches else None
    attempt = attempt_of(prior.get("attempt")) + 1 if matches else 1
    context = ResumeContext(
        dir=cell_dir, is_resume=matches, last_ckpt=last, attempt=attempt
    )
    return context, mark


def _adopted_context(cell_dir: Path, record: dict) -> ResumeContext:
    """The context the first task of this attempt recorded in ``record``."""
    attempt = attempt_of(record.get("attempt"))
    is_resume = record.get("is_resume")
    last = record.get("last_ckpt")
    if (
        attempt < 1
        or not isinstance(is_resume, bool)
        or not (last is None or isinstance(last, str))
    ):
        raise ValueError(
            f"{cell_dir / STATUS_FILE} is this attempt's record, written by "
            "its first task, but does not hold the resume context that task "
            "decided (attempt, is_resume, last_ckpt), so this task cannot "
            "take the same one."
        )
    path = None if last is None else cell_dir / last
    if path is not None and not path.exists():
        raise FileNotFoundError(
            f"{path}: the first task of this attempt resumes from this "
            "checkpoint, which this task cannot find, so the two would resume "
            "from different points."
        )
    return ResumeContext(
        dir=cell_dir, is_resume=is_resume, last_ckpt=path, attempt=attempt
    )


def recorded_checkpoint(cell_dir, last_ckpt: Path | None) -> str | None:
    """``last_ckpt`` as a record holds it: relative to the cell's dir, where
    `discover_last_ckpt` finds it, so a task on another node, where the dir
    may be mounted elsewhere, finds it too."""
    if last_ckpt is None:
        return None
    try:
        return Path(last_ckpt).relative_to(Path(cell_dir)).as_posix()
    except ValueError:
        return Path(last_ckpt).as_posix()


# In a running IPython shell, watch its cells from this import on, so a class
# statement run after it is pinned to its cell (``_class_sites``).
_cell_watch()


@contextlib.contextmanager
def judging_quietly():
    """Warnings recorded, not shown, and every warn-once memory as it was on
    the way out; yields the list they are recorded in. What mushin's
    submitit driver sees while it judges a cell (a module it finds edited, a
    project past the file cap) is the job's to warn about, in the job's
    process, when the cell is submitted; for a cell the driver settles, no
    job will, and the driver shows what was recorded. A later run in this
    process must still warn (#345)."""
    import warnings

    flags = (
        _TRUNCATION_WARNED,
        _FAILURE_WARNED,
        _LATER_TRUNCATION_WARNED,
        _NOTEBOOK_TRUNCATION_WARNED,
        _NOTEBOOK_ANNOTATION_WARNED,
        _NOTEBOOK_FAILURE_WARNED,
        _CELL_SCAN_WARNED,
        _HISTORY_WARNED,
        _MODULES_UNRECORDED_WARNED,
        _TARGET_UNRECORDED_WARNED,
    )
    saved = [list(flag) for flag in flags]
    # By list, not by key: a load seen anew inside (a module reloaded since)
    # replaces its entry, whose flag must start unwarned, not the old load's.
    loads = {id(seen[2]): (seen[2], seen[2][0]) for seen in _LOAD_BASELINE.values()}
    try:
        with warnings.catch_warnings(record=True) as caught:
            # Every one, whatever the filters say now: they are applied when
            # a recorded warning is shown.
            warnings.simplefilter("always")
            yield caught
    finally:
        for flag, before in zip(flags, saved, strict=True):
            flag[:] = before
        for warned, value in loads.values():
            warned[0] = value
        for seen in _LOAD_BASELINE.values():
            if id(seen[2]) not in loads:
                seen[2][0] = False
