# Copyright 2023, MASSACHUSETTS INSTITUTE OF TECHNOLOGY
# SPDX-License-Identifier: MIT
"""`mushin.collect`: finish a run submitted with ``run(..., wait=False)``
(#345).

Such a run submits its jobs, names them in its launch files (`_jobs`) and
returns. Until it is collected it is in the state of a waited run whose
driver stopped mid-wait: its launch files are kept, no manifest is written,
and the budget start file stays, which `show`, `cancel` and resume already
read. Collect does the rest of the driver's work once every job has ended.
It rebuilds the jobs from their files and waits on them with the launcher's
own `_wait`, so a job that ended without a result becomes a failed cell by
the waited run's rules, of which there is one copy. It gives the cells the
driver settled without a job the returns the driver gave them, and hands
every return to the workflow's `jobs_post_process`, as `run()` does, so the
manifest, the failures and the dataset are a waited run's.

Standard library at module level: `import mushin` loads this module, and
submitit, Hydra and the launcher plugin are imported only by a collect.
"""

from __future__ import annotations

import contextlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any


def collect(working_dir, metrics_filename="mushin_metrics.json"):
    """Build the dataset of a sweep submitted with ``run(..., wait=False)``,
    once its jobs have ended.

    ``run(launcher="submitit_slurm", wait=False, working_dir=...)`` submits
    the sweep's jobs and returns at once, so the driver need not stay
    connected while they queue and run. Collect then finishes the run as a
    waited ``run()`` would have: each cell whose job ended without a result
    (out of memory, ``scancel``, a time limit) is recorded failed, the sweep
    manifest is written, the run's launch files and budget start file are
    removed, and the dataset is returned. Call it from a new Python session
    if you like: it needs no import of the script that ran the sweep. For a
    relative ``working_dir``, call it from the directory ``run()`` was
    called in.

    Parameters
    ----------
    working_dir : str or os.PathLike
        The run's ``working_dir``.
    metrics_filename : str or Sequence[str], optional
        For a run with nothing left to collect (collected already, run with
        ``wait=True``, or its jobs cancelled with `mushin.cancel`): the
        metrics files ``load_from_dir`` reads. Collecting such a run reloads
        it and writes nothing.

    Returns
    -------
    xarray.Dataset
        The sweep's dataset, as ``run()`` returns it.

    Raises
    ------
    FileNotFoundError
        ``working_dir`` is not a sweep's directory.
    ValueError
        Another ``run()`` or collect is running in ``working_dir``, from any
        process (nothing is written): two would record the same cells.
    RuntimeError
        A job of the run has not ended: queued, running, or requeued after
        preemption (nothing is written; collect again later). Or a job's
        end cannot be read here: ``sacct`` does not list it (the state reads
        ``UNKNOWN``) and ``scontrol`` lists it as not ended or cannot be
        asked, or a ``submitit_local`` run was submitted from another host.
        Or the jobs' files cannot be loaded here: their submissions,
        or a result whose type does not import here (nothing is written;
        collect where it does). Or ``working_dir`` is not the dir the run
        was submitted in, but a copy or a move of it (nothing is written).
        Or, under ``on_error="raise"``, a cell failed: its own error is
        raised, once every cell is recorded, as a waited run raises it. Or
        the run's ``multirun.yaml`` cannot be read, so the run to collect is
        unknown, or its grid cannot be counted, so a removed launch file
        could go unseen (nothing is written).
    ImportError
        The ``slurm`` extra is not installed.

    Notes
    -----
    A SLURM job's end is read from ``sacct``, as submitit reads it; a
    ``submitit_local`` job's from its process, on the host that submitted
    it.

    Collect unpickles the jobs' submission and result files under the
    sweep's ``.submitit/`` folder, which hold the task and what it
    returned or raised, so collect a ``working_dir`` you trust, with the
    task's code and the types it returns or raises importable as in the
    jobs, and keep
    ``.submitit/`` until the run is collected. While it
    waits on the jobs, collect sets Hydra's process-wide state to the
    driver's, and restores it after.

    A job that died gives no result: collect waits for those files once,
    as long as submitit waits for one (15 seconds), then records the cells.

    Examples
    --------
    >>> summary = sweep.run(seed=mushin.multirun([0, 1, 2]),
    ...                     launcher="submitit_slurm", working_dir="runs/a",
    ...                     wait=False)  # doctest: +SKIP
    >>> # later, perhaps from a new session
    >>> ds = mushin.collect("runs/a")  # doctest: +SKIP
    """
    from .workflows import MultiRunMetricsWorkflow

    wf = MultiRunMetricsWorkflow().collect(working_dir, metrics_filename)
    return wf.to_xarray()


def collect_into(wf, working_dir, metrics_filename):
    """`MultiRunMetricsWorkflow.collect`: finish the run in ``working_dir``
    into ``wf``, and return it."""
    from ._jobs import JOBS_DIR, driving

    root = Path(working_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"mushin.collect: {str(root)!r} is not a directory")
    root = root.resolve()
    multirun_cfg = _multirun(root)
    # Collect records cells, as a driver does, so it holds the dir's driver
    # lock while it runs, as run() does: a run() started meanwhile (a
    # resume, once the jobs have ended) would write the cells collect
    # records, and so would a second collect. A dir with no launch file has
    # nothing to collect, and is not given the lock's file.
    held = (
        driving(root, "mushin.collect")
        if (root / JOBS_DIR).is_dir()
        else contextlib.nullcontext()
    )
    with held:
        return _collect(wf, root, multirun_cfg, metrics_filename)


def _collect(wf, root: Path, multirun_cfg, metrics_filename):
    """`collect_into`, for sweep dir ``root``, whose driver lock it holds,
    and its ``multirun_cfg``."""
    from ._jobs import _refuse_sending, read_launches

    run_id = _run_stamp(multirun_cfg)
    if run_id is not None:
        # Its driver stopped while it sent jobs, before it recorded which:
        # nothing names them to wait on.
        _refuse_sending(root, "mushin.collect", run_id)
    # A workflow collected on keeps nothing of a run it held before, whatever
    # collect does next: raises, reloads, or post-processes.
    _forget_run(wf)
    wf.working_dir = root
    launches, bad = read_launches(root)
    if run_id is not None:
        unread = [p.name for p in bad if p.name.startswith(f"{run_id}.")]
        if unread:
            raise RuntimeError(
                f"mushin.collect could not read this run's launch files {unread} in "
                f"{str(root / 'mushin_jobs')!r}, which name its jobs; nothing was "
                "written."
            )
    ours = [launch for launch in launches if launch.run_id == run_id]
    if run_id is None or not any(launch.cells for launch in ours):
        # Nothing left to collect: the run was collected, waited on, or its
        # jobs cancelled (`cancel` removes a launch once its jobs are over).
        wf.load_from_dir(root, metrics_filename)
        return wf
    # The run is not finished until a collect succeeds: until then its
    # `to_xarray` raises, saying to collect.
    wf._awaiting_collect = True
    waited = [launch.path.name for launch in ours if not launch.detached]
    if waited:
        raise RuntimeError(
            f"mushin.collect: the launches {waited} in {str(root)!r} were not "
            "submitted with wait=False: a driver is waiting on their jobs, or was "
            "until it was stopped. Let a running driver finish; otherwise, once "
            "the jobs have ended, run the sweep again with `resume=True`, which "
            "reuses the cells they completed (or `mushin.cancel` them)."
        )
    _refuse_missing(root, ours, multirun_cfg)
    plugin = _plugin()
    for launch in ours:
        if launch.cells and launch.submitit_folder is None:
            raise RuntimeError(
                f"mushin.collect cannot rebuild the jobs of {launch.path.name}, "
                "written without their submitit folder."
            )
    rebuilt = {launch.path: plugin.rebuild_jobs(launch) for launch in ours}
    _refuse_unended(root, ours, rebuilt, plugin)
    for launch in ours:
        if launch.cells and not Path(launch.folder).is_dir():
            # The jobs' files are gone from where the run put them: its dir
            # moved, say. The folder may lie anywhere (logs on scratch), so
            # only its being there is checked here; the dir the cells are
            # recorded in is checked once the submission is loaded (#414).
            raise RuntimeError(
                f"mushin.collect: the jobs of {launch.path.name} keep their files "
                f"in {launch.folder!r}, which is not there; nothing was written. "
                "Collect a copied or moved run in the dir it was submitted in."
            )
    plugin.await_results([job for jobs in rebuilt.values() for job in jobs])
    # Every submission is loaded before any cell is recorded, so a file that
    # will not load stops collect with nothing written.
    loaded = {
        launch.path: plugin.load_submission(launch, rebuilt[launch.path])
        for launch in ours
        if launch.cells
    }
    # Where a dead or settled cell is recorded: with the jobs' files moved
    # into this dir by hand, still the original.
    for launch in ours:
        if launch.sweep_dir is not None:
            _refuse_elsewhere(root, launch.sweep_dir)
            if launch.path in loaded:
                # Composed in the dir the driver resolved, before any cell
                # is: the submitted `hydra.sweep.dir` may resolve to another
                # dir here, or to none (review of #414).
                plugin.pin_sweep_dir(loaded[launch.path][0], launch.sweep_dir)
        elif launch.path in loaded:
            # A launch file from before the sweep dir was recorded: the dir
            # as the submission names it, resolved here, as before.
            _refuse_elsewhere(root, plugin.sweep_dir(*loaded[launch.path]))
    # And every result: one that does not load here would be read as a job
    # that gave none, and a completed cell recorded failed.
    plugin.load_results([job for jobs in rebuilt.values() for job in jobs])
    # A batch whose cells all settled composes them with another batch's
    # launcher, which is the same one, sent with the same config.
    anyone = next(iter(loaded.values()))
    returns: dict[int, Any] = {}
    for launch in ours:
        launcher, state = loaded.get(launch.path, anyone)
        returns.update(
            plugin.collect_launch(launcher, state, launch, rebuilt[launch.path])
        )
    # Every launch of a run carries the same pickled runner.
    runner = anyone[0].task_function
    jobs = [returns[num] for num in sorted(returns)]
    _finish(wf, root, ours, runner, jobs)
    return wf


def _finish(wf, root: Path, launches, runner, jobs) -> None:
    """What `run()` does once its launch returns, for the returns ``jobs``
    (in job order) of ``launches``, the run's, whose ``runner`` was
    pickled with its jobs."""
    from hydra.core.utils import JobStatus

    from ._hydra import job_return_value, zen_resolves
    from ._jobs import forget_launch
    from .workflows import _remove_budget_start

    if runner.on_error == "raise":
        failed = [job for job in jobs if job.status != JobStatus.COMPLETED]
        if failed:
            # As the sweeper raises it once the batch is waited on: every
            # cell is recorded, no manifest is written, and the budget start
            # is left. The jobs have ended, so the launch is done with, and a
            # second collect reloads, as `load_from_dir` after a raising run.
            for launch in launches:
                forget_launch(launch.path)
            raise job_return_value(failed[0])
    # As run() leaves the workflow for `jobs_post_process`.
    wf.working_dir = root
    wf._on_error = runner.on_error
    wf._task_resolves = zen_resolves(runner.task)
    lineage = runner.lineage or {}
    wf._notes, wf._tags = lineage.get("notes"), lineage.get("tags")
    wf._lineage_from_prior = False
    # Before the post-processing, which can raise on its own, as in run().
    _remove_budget_start(runner, jobs, str(root))
    wf.jobs = jobs
    wf.jobs_post_process()
    wf._awaiting_collect = False
    for launch in launches:
        forget_launch(launch.path)


def _forget_run(wf) -> None:
    """Reset what a workflow holds of a run, as `run()` does before it
    launches and `load_from_dir` before it loads."""
    wf._multirun_task_overrides = {}
    wf._interpolated_cells = None
    wf._interpolated_records = {}
    wf._interpolated_decision = None
    wf._target_dir_multirun_overrides = None
    wf._loaded_job_choices = None
    wf._job_metrics_by_index = None
    wf._run_stamps = None
    wf._manifest = None
    wf._metrics_by_combo = {}
    wf.jobs = []
    wf.cfgs = []
    wf.metrics = {}
    wf.failures = []
    wf.skipped = []
    wf.multirun_working_dirs = None


def _multirun(root: Path):
    """``root``'s multirun.yaml, which names the run to collect (`run()`
    sets it) and its grid. Raises, writing nothing, when there is none, or
    it cannot be read: the run to collect is then unknown."""
    from ._hydra import YamlReadError
    from ._sweep_io import multirun_path, read_multirun

    path = multirun_path(root)
    # A path there that is no file (a directory, a broken link) is a
    # multirun.yaml that cannot be read, said below, not none at all.
    if not path.exists() and not path.is_symlink():
        raise FileNotFoundError(
            f"mushin.collect: no multirun.yaml in {str(root)!r}: not a sweep's "
            "working_dir, or none of its cells was launched."
        )
    try:
        return read_multirun(root)
    except (OSError, YamlReadError) as error:
        raise RuntimeError(
            f"mushin.collect: {str(path)!r} cannot be read "
            f"({type(error).__name__}: {error}), so the run to collect is "
            "unknown; nothing was written."
        ) from error


def _run_stamp(multirun_cfg) -> str | None:
    """The run a multirun.yaml names; None for a sweep from before runs
    were named."""
    from ._hydra_yaml import hydra_run_stamp

    return hydra_run_stamp(multirun_cfg)


def _refuse_elsewhere(root: Path, path: str) -> None:
    """Raise, writing nothing, unless ``path``, the run's sweep dir, lies
    under ``root``. A launch file names it as the driver resolved it,
    absolute; one from before that field leaves it to the jobs' submission,
    which names it as ``run()`` was given it, and collect, recording a cell
    there, makes it absolute against this process's working directory, so
    ``path`` is resolved that way. In a copy of the dir a run was submitted
    in, it names the original (and, from an older launch file, for a
    relative ``working_dir`` collected from another dir, a dir under that
    one): collect would read one dir's jobs and record their cells in
    another. Compared by path components, not by text: ``sweep-orig`` is
    not under ``sweep``."""
    where = Path(path).resolve()
    if where.is_relative_to(root):
        return
    shown = repr(path)
    if not Path(path).is_absolute():
        shown += f", which from this process's working directory is {str(where)!r}"
    raise RuntimeError(
        f"mushin.collect: this run was submitted in another dir than "
        f"{str(root)!r}, as its jobs record their cells in {shown}; nothing was "
        "written. Collect a copied or moved run in the dir it was submitted in, "
        "and one given a relative `working_dir` from the dir its run() was "
        "called in."
    )


def grid_size(multirun_cfg) -> int | None:
    """The number of cells in the grid a sweep's ``multirun.yaml`` (as
    `load_from_yaml` reads it) launches, or None when it cannot be counted
    (`_grid` says why): Hydra's basic sweeper runs one cell per element of
    the Cartesian product of its swept overrides, so the count is the
    product of their lengths.

    Another sweeper decides its own cells, so its sweep has no grid to
    count: `collect` then checks only for gaps among the cells its launch
    files name, and `latest_run_dirs` skips the job-number step. A file
    that names no sweeper, or holds no grid that parses, is damaged, and
    each caller treats it as it treats a multirun.yaml it cannot read:
    `collect` refuses the run, and `latest_run_dirs` warns before taking
    every dir, never in silence."""
    return _grid(multirun_cfg).cells


@dataclass(frozen=True)
class _Count:
    """`_grid`'s answer: ``cells``, the grid's count, or None; ``sweeper``,
    the sweeper's ``_target_`` as written (None when the file names none);
    and ``why``, when ``cells`` is None, why not."""

    cells: int | None
    sweeper: str | None
    why: str | None = None

    @property
    def another_sweeper(self) -> bool:
        """Whether a sweeper other than Hydra's basic one ran the sweep: it
        decides its own cells, so there is no grid to count."""
        from ._hydra import BASIC_SWEEPER

        return self.sweeper is not None and self.sweeper != BASIC_SWEEPER


def _grid(multirun_cfg) -> _Count:
    """The grid a sweep's ``multirun.yaml`` launches, counted from its task
    overrides (``hydra.overrides.task``) as written, which is what Hydra's
    basic sweeper parsed to launch the cells: an interpolation in a swept
    value is one element, whatever it resolves to, and is not resolved
    here. Not counted, with the reason: another sweeper ran the sweep; the
    file names no sweeper, or holds no list of task overrides; or an
    override does not parse (Hydra's parser refuses it, or it sweeps with
    ``glob``/``interval``, which mushin cannot lay out as a grid)."""
    import math

    from hydra.errors import OverrideParseException
    from omegaconf import OmegaConf

    from .workflows import BaseWorkflow, multirun

    tree = (
        OmegaConf.to_container(multirun_cfg, resolve=False)
        if OmegaConf.is_config(multirun_cfg)
        else multirun_cfg
    )
    hydra = tree.get("hydra") if isinstance(tree, dict) else None
    hydra = hydra if isinstance(hydra, dict) else {}
    sweeper = hydra.get("sweeper")
    target = sweeper.get("_target_") if isinstance(sweeper, dict) else None
    count = _Count(None, target if isinstance(target, str) else None)
    if count.another_sweeper:
        return _Count(None, count.sweeper, f"its sweeper is {count.sweeper!r}")
    if count.sweeper is None:
        return _Count(None, None, "it names no sweeper (hydra.sweeper._target_)")
    overrides = hydra.get("overrides")
    task = overrides.get("task") if isinstance(overrides, dict) else None
    if not (isinstance(task, list) and all(isinstance(t, str) for t in task)):
        return _Count(
            None,
            count.sweeper,
            "it holds no list of task overrides (hydra.overrides.task)",
        )
    try:
        parsed = BaseWorkflow._parse_overrides(task)
    # Hydra's parser refusing an override, or mushin's refusal of a sweep it
    # cannot lay out as a grid (`_parse_overrides`): no other error is the
    # file's, so none other is taken for one.
    except (OverrideParseException, ValueError) as error:
        return _Count(
            None,
            count.sweeper,
            f"its overrides do not parse ({type(error).__name__}: {error})",
        )
    cells = math.prod(len(v) for v in parsed.values() if isinstance(v, multirun))
    return _Count(cells, count.sweeper)


def _refuse_missing(root: Path, launches, multirun_cfg) -> None:
    """Refuse a run some of whose cells no launch file names: its sweep has
    more cells (as its multirun.yaml, ``multirun_cfg``, gives the grid) than
    its launches hold, so a launch file was removed (by hand, or by
    `cancel` once its jobs were cancelled), and a dataset of the rest would
    read as the whole sweep. Hydra numbers a sweep's cells 0, 1, ... across
    its batches.

    Refuse too a run of Hydra's basic sweeper whose grid cannot be counted
    (`_grid`): a removed launch file of its last cells would go unseen. A
    run of another sweeper, which decides its own cells, has no grid to
    count: only a gap below its highest named cell is seen."""
    named = {cell.num for launch in launches for cell in launch.cells}
    named |= {cell.num for launch in launches for cell in launch.settled}
    grid = _grid(multirun_cfg)
    if grid.cells is None and not grid.another_sweeper:
        raise RuntimeError(
            f"mushin.collect: the grid of the run in {str(root)!r} cannot be "
            f"counted from its multirun.yaml ({grid.why}), so a launch file of "
            "its last cells could be missing unseen; nothing was written. "
            "`mushin.show` lists what its cells recorded, and a run with "
            "`resume=True` reuses the cells that completed and runs the rest."
        )
    cells = max(named) + 1 if grid.cells is None else grid.cells
    missing = sorted(set(range(max(cells, max(named) + 1))) - named)
    if missing:
        raise RuntimeError(
            f"mushin.collect: no launch file in {str(root / 'mushin_jobs')!r} names "
            f"cells {missing[:10]}{' ...' if len(missing) > 10 else ''} of this run, "
            "so it cannot be collected whole; nothing was written. "
            "`mushin.show` lists what its cells recorded, and a run with "
            "`resume=True` reuses the cells that completed and runs the rest."
        )


def _refuse_unended(root: Path, launches, rebuilt, plugin) -> None:
    """Raise unless every job of ``launches`` has ended, writing nothing:
    `_wait` would record a cell whose job still runs as dead. A SLURM job
    has ended once each of its tasks wrote its result, unless the controller
    shows the job requeued after the run that wrote it, or that run still
    going (the launcher's `_rerun_of`, #419), or once SLURM says it has
    (`_jobs.slurm_ended`: an end state in its accounting, or PREEMPTED or
    NODE_FAIL with no requeue, or, for a job its accounting does not list, an
    end state the controller shows or no listing there; submitit's own test
    also takes, for one, SUSPENDED and other states a job resumes from), the
    rule a waiting driver waits by;
    a local job, once its process is no longer running, which only its host
    can tell. Counted per job (``rebuilt``, one per job): a job of several
    cells (``cells_per_job``, #348) is one job however many cells name it."""
    from collections import Counter

    from ._jobs import _local_state

    states: Counter = Counter()
    hosts = set()
    total = 0
    for launch in launches:
        jobs = rebuilt[launch.path]
        total += len(jobs)
        if not launch.cells:
            continue
        if launch.executor == "local":
            state = _local_state(launch, launch.cells, own_command=True)
            if state == "unknown":
                hosts.add(launch.host)
            elif state == "live":
                states["RUNNING"] += len(jobs)
            continue
        for state in plugin.slurm_states(jobs):
            if state != "ENDED":
                states[state.split()[0] if state.split() else "UNKNOWN"] += 1
    if hosts:
        raise RuntimeError(
            f"mushin.collect: this run's submitit_local jobs ran on {sorted(hosts)}, "
            "and only that host, in the pid namespace they ran in, can tell "
            "whether they have ended. Collect it there; nothing was written."
        )
    if states:
        count = sum(states.values())
        listed = ", ".join(f"{s}: {n}" for s, n in sorted(states.items()))
        hint = (
            " UNKNOWN is a job sacct did not report (it may not be listed yet, "
            "or sacct may not be available or reach the job's cluster here) "
            "that scontrol still lists as queued or running, or could not be "
            "asked about."
            if "UNKNOWN" in states
            else ""
        )
        raise RuntimeError(
            f"mushin.collect: {count} of {total} jobs ({listed}) of the run in "
            f"{str(root)!r} have not ended; nothing was written. Collect again "
            f"once they have (`mushin.show` lists the cells).{hint}"
        )


def _plugin():
    """mushin's submitit launcher module, as Hydra's plugin scan left it
    (the scan executes the module again, rebinding what it defines)."""
    import importlib

    from hydra.core.plugins import Plugins

    Plugins.instance()
    # The package ships the module; without the `slurm` extra it imports
    # and defines nothing.
    module = importlib.import_module("hydra_plugins.mushin_submitit.launcher")
    if getattr(module, "rebuild_jobs", None) is None:
        raise ImportError(
            "mushin.collect needs submitit and hydra-submitit-launcher: pip "
            "install 'mushin-py[slurm]'"
        )
    return module
