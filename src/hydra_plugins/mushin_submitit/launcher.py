# Copyright 2023, MASSACHUSETTS INSTITUTE OF TECHNOLOGY
# SPDX-License-Identifier: MIT
"""The launchers behind `run(launcher="submitit_slurm")` and `"submitit_local"`.

They are hydra-submitit-launcher's own launchers, changed in three places.
They submit only the cells that need a job: a cell `sample=` leaves out, a
resume reuses or a `cache_dir` holds is settled in the driver first, by the
runner's own rules. And they wait on every job: the plugin waits in a list
comprehension, so the first job that ends without a result (killed out of
memory, on a failed node, by `scancel` or at a time limit before Python could
act, or raised outside the task, as when it cannot import it) raises from the
driver while the later jobs still run, unobserved, and the sweep records
nothing. Here a job that ends without a result comes back to mushin as a
failed cell, which `on_error` then handles as it does a task that raised,
unless the cell's own record holds the result the job could not return
(#345). And with ``cells_per_job`` above 1, each job runs several cells, one
after another, so a sweep of many short cells costs fewer jobs (#348).

`run()` sends the plugin's two names here (`mushin_submitit_slurm` and
`mushin_submitit_local`); their config is the plugin's, field for field, plus
``cells_per_job``, so `launcher_config` and `submitit_slurm_config` work
unchanged.

For mushin's runner, each launch also names its jobs in a launch file
under `<working_dir>/mushin_jobs/` until it has waited on them, so
`mushin.show` can list the cells whose jobs have not started (`queued`).
Until that file is written, a sending record beside it says that the jobs
are being sent (`mushin._jobs.record_sending`): a driver stopped in between
leaves jobs nothing else names, and the record stops a later run until
someone has looked.

Under `run(..., wait=False)` a launch records its jobs and returns without
waiting on them; `mushin.collect` later rebuilds the jobs from their files
and waits on them with this launcher's own `_wait`, in another process
(`rebuild_jobs` and the functions after it), so a detached run's cells are
judged by the rules a waited run's are.

Hydra imports every module under `hydra_plugins` whenever any Hydra
application starts, and reports an ImportError there as a warning (an error
under `-W error`). So this module imports nothing heavy, and without the
plugin it defines nothing. mushin itself is imported only on a launch of
mushin's runner.
"""

import contextlib
import copy
import functools
import logging
import math
import os
import re
import shlex
import subprocess
import sys
import weakref
from dataclasses import dataclass
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)

try:
    from hydra_plugins.hydra_submitit_launcher import config as _plugin_config
    from hydra_plugins.hydra_submitit_launcher import (
        submitit_launcher as _plugin_launcher,
    )
except ImportError:  # no `slurm` extra: nothing to define
    _plugin_launcher = None

if _plugin_launcher is not None:
    from hydra.core.config_store import ConfigStore
    from hydra.core.singleton import Singleton
    from hydra.core.utils import JobReturn, filter_overrides
    from omegaconf import OmegaConf, open_dict, read_write

    class _MushinSubmititMixin:
        """Submit as the plugin does, but only the cells that need a job,
        several to a job when ``cells_per_job`` says so (#348); wait on every
        job (#345).

        Holds nothing but its config: the launcher is pickled into every job
        (`map_array(self, ...)`, or a `_CellGroup` holding it) and into
        `checkpoint()`'s resubmission."""

        def __init__(self, *, cells_per_job=1, **params):
            # Kept out of the plugin's params: `_submit` hands those to
            # submitit's `update_parameters`, which refuses a key it does not
            # know (#348).
            super().__init__(**params)
            self._cells_per_job = cells_per_job

        def __call__(self, *args, **kwargs):
            """The plugin's `__call__`, which runs a cell's Hydra job in the
            job, once the job has recorded which run of it this is
            (`_begin_run`)."""
            _begin_run()
            return super().__call__(*args, **kwargs)

        def setup(self, *, hydra_context, task_function, config):
            """The plugin's `setup`, then the checks of its config (the time
            limit, ``--requeue`` for ``max_num_timeout``, ``cells_per_job``):
            Hydra sets the launcher up before it writes anything for the
            sweep (``multirun.yaml``), and `launcher_config` and a raw
            ``hydra.launcher.cells_per_job`` override both arrive here."""
            super().setup(
                hydra_context=hydra_context,
                task_function=task_function,
                config=config,
            )
            _refuse_no_time_before_signal(self._EXECUTOR, self.params)
            _requeue_for_timeouts(self._EXECUTOR, self.params)
            cells = self._cells_per_job
            # Not a bool: `True` is an int, but not a count anyone means.
            if isinstance(cells, bool) or not isinstance(cells, int) or cells < 1:
                raise ValueError(
                    f"cells_per_job must be a whole number >= 1, got {cells!r}"
                )
            if cells == 1:
                return
            tasks = _tasks_per_job(self.params)
            if tasks > 1:
                # Every task of a job runs every cell (#365), so several
                # tasks cannot share out a job's cells.
                raise ValueError(
                    f"cells_per_job={cells} needs a job of one task; this "
                    f"launcher config gives each job {tasks} tasks "
                    "(tasks_per_node x nodes). Use cells_per_job=1 for a "
                    "cell of several tasks, such as DDP."
                )
            if not getattr(task_function, "_mushin_collects_dead_jobs", False):
                # A dead job's cells are sorted out from their records, which
                # only mushin's runner writes.
                raise ValueError(
                    f"cells_per_job={cells} runs only a mushin sweep's cells "
                    "(`run()`), not a plain Hydra task function."
                )

        def launch(self, job_overrides, initial_job_idx):
            runner = self.task_function
            # `run(wait=False)` (#345): the jobs are recorded for
            # `mushin.collect`, and left running.
            detached = getattr(runner, "_mushin_collects_dead_jobs", False) and (
                getattr(runner, "detached", False) is True
            )
            if detached:
                _refuse_another_sweeper(self.config)
            settled = self._settled_in_driver(job_overrides, initial_job_idx)
            numbers = [initial_job_idx + i for i in range(len(job_overrides))]
            if len(settled) == len(numbers):
                # Nothing to submit: no executor (on SLURM it wants `srun`),
                # but the sweep dir as `_submit` leaves it.
                sweep_dir = Path(str(self.config.hydra.sweep.dir))
                sweep_dir.mkdir(parents=True, exist_ok=True)
                if "mode" in self.config.hydra.sweep:
                    mode = int(str(self.config.hydra.sweep.mode), 8)
                    os.chmod(sweep_dir, mode=mode)
                if detached:
                    # Recorded for collect all the same: another batch may
                    # leave its jobs running. run() removes the file when
                    # none does.
                    self._record_launch([], [], settled, job_overrides, initial_job_idx)
                return [settled[n] for n in numbers]
            sending_nums = [n for n in numbers if n not in settled]
            # The launch file's path, known before any job is sent. Until
            # the file names the jobs, a record beside it says they are
            # being sent: a driver stopped in between leaves jobs nothing
            # else names, and the record stops a later run (`_jobs.
            # record_sending`). And a driver that waits holds the file's
            # marker locked from before the file is written, so `show`
            # never finds the file with no driver waiting on it while one
            # does, which a job that died in between would drop out of
            # the view.
            planned = self._planned_launch(sending_nums[0])
            sending = self._record_sending(planned, sending_nums)
            jobs = launch = None
            # What the submission sent, made out by `_sending` around the
            # one section that sends; whatever raises before it has sent
            # nothing.
            sent = _Sent()
            try:
                with _waiting_on(None if detached else planned, self._EXECUTOR):
                    jobs, job_params = self._submit(
                        job_overrides, initial_job_idx, skip=settled, sent=sent
                    )
                    launch = self._record_launch(
                        jobs,
                        job_params,
                        settled if detached else None,
                        job_overrides,
                        initial_job_idx,
                    )
                    if launch is not None:
                        _forget_sending(sending)
                    if detached:
                        if launch is not None:
                            _hold(jobs)
                            returns = {
                                p[2]: _pending_return(job)
                                for job, p in zip(jobs, job_params, strict=True)
                            }
                            returns.update(settled)
                            return [returns[n] for n in numbers]
                        # Nothing would find these jobs later.
                        log.warning(
                            "mushin could not record this launch's jobs for "
                            "`mushin.collect`, so it waits on them, as with "
                            "wait=True."
                        )
                    waited = self._wait(jobs, job_params)
            except Exception:
                if jobs is None:
                    # The submission raised, or what comes before it: what
                    # it sent decides the record's fate.
                    self._after_failed_send(sending, sent)
                # `_wait` raises only once it has visited every job, but a
                # job it could not tell had ended may still be queued: then
                # the launch stays, and so does a sending record that stands
                # for a launch file that could not be written. Without
                # either (a plain Hydra task) the scheduler is not asked
                # again.
                elif all(_ended(job) for job in jobs):
                    _forget(launch)
                    _forget_sending(sending)
                raise
            # A BaseException (Ctrl-C, SystemExit) leaves the launch: its
            # jobs may still be queued, and `show` keeps listing them so.
            _forget(launch)
            _forget_sending(sending)
            returns = dict(zip([p[2] for p in job_params], waited, strict=True))
            returns.update(settled)
            return [returns[n] for n in numbers]

        def _planned_launch(self, first) -> Path | None:
            """The launch file `_record_launch` writes for a launch whose
            first job is number ``first``; None for a task function other
            than mushin's runner, which gets none."""
            runner = self.task_function
            run_id = getattr(runner, "run_id", None)
            if not getattr(runner, "_mushin_collects_dead_jobs", False) or not run_id:
                return None
            from mushin._jobs import launch_path

            return launch_path(Path(str(self.config.hydra.sweep.dir)), run_id, first)

        def _record_sending(self, planned, nums) -> Path | None:
            """Record, beside the launch file ``planned``, that the jobs of
            cells ``nums`` are being sent (`mushin._jobs.record_sending`);
            return the record's path, or None with no ``planned`` or when
            the record cannot be written, which warns: the sweep goes on."""
            if planned is None:
                return None
            try:
                import socket

                from submitit.core.utils import JobPaths

                from mushin._jobs import record_sending

                folder = JobPaths.get_first_id_independent_folder(
                    self.params["submitit_folder"]
                )
                return record_sending(
                    planned,
                    run_id=self.task_function.run_id,
                    executor=self._EXECUTOR,
                    folder=str(folder),
                    host=socket.gethostname(),
                    nums=nums,
                )
            except Exception as exc:  # noqa: BLE001 - the sweep goes on
                log.warning(
                    "mushin could not record that this launch's jobs are being "
                    "sent: if this driver stops before it records them, a later "
                    f"run() will not know that they may still run ({exc!r})."
                )
                return None

        def _after_failed_send(self, sending, sent) -> None:
            """The submission raised, or what comes before it in `launch`
            or `_submit` did, having sent what ``sent`` (a `_Sent`) makes
            out. Name the jobs it started in a launch file, which a later
            run reads as any other (they run on: stopping a local job's
            controller would orphan its task), and remove the sending
            record; nothing sent (as before the sending section, where the
            executor is built and the sweep dir made), remove it. Where
            what was sent is not known, the record stays, and a later run
            refuses the dir until someone has looked."""
            if sending is None or not sent.known:
                return
            if sent.jobs:
                if self._record_launch(sent.jobs, sent.params) is None:
                    return
                # Held, as a detached launch's are: dropped while running,
                # a `Popen` warns whenever it is collected.
                _hold(sent.jobs)
            _forget_sending(sending)

        def _settled_in_driver(self, job_overrides, initial_job_idx):
            """The JobReturns of the cells mushin's runner says need no job
            (left out by ``sample=``, reused by a resume, or a ``cache_dir``
            hit), by job number, so only the rest are submitted, under their
            own job numbers (#345).

            A cell is composed in the driver only when it may need no job, and
            not at all when the sweep has Hydra callbacks, which `run_job`
            calls for each job. Every cell is decided before any is recorded.
            A resume reads each completed cell from where it set it aside
            before the launch (`_PriorCells.for_resume`), never from a dir
            another cell's job writes, so every reusable cell is settled here,
            whatever dirs a renumbered grid gives the cells. A cell that
            cannot be settled here, for whatever reason, is left to its job,
            which decides as before; the driver warns once. The warnings
            judging a cell gives (`judging_quietly`) are shown, once each,
            for the cells settled here, which no job of their own will judge
            again; a submitted cell's job gives its own."""
            runner = self.task_function
            settles = getattr(runner, "settles_in_driver", None)
            if not (
                getattr(runner, "_mushin_collects_dead_jobs", False)
                and settles is not None
                and settles()
                and not OmegaConf.select(self.config, "hydra.callbacks")
            ):
                return {}
            from mushin._console import warn_best_effort
            from mushin._resume import judging_quietly

            settled, writes, said, errors = {}, {}, {}, []
            environment = 0
            reuses = runner._reuses()
            for i, overrides in enumerate(job_overrides):
                idx = initial_job_idx + i
                if not runner.may_settle(idx, reuses):
                    continue
                try:
                    with self._composed(overrides, idx, f"driver_{idx}") as ret:
                        with judging_quietly() as caught:
                            result = runner.settle_in_driver(ret)
                            if result is None and runner.reads_environment(ret):
                                environment += 1
                        if result is not None:
                            ret.status, ret.return_value, writes[idx] = result
                            settled[idx] = ret
                            said[idx] = list(caught)
                except Exception as exc:  # noqa: BLE001 - its job decides
                    errors.append((idx, exc))
            for idx in list(settled):
                try:
                    for write in writes[idx]:
                        write()
                except Exception as exc:  # noqa: BLE001 - its job rewrites the dir
                    errors.append((idx, exc))
                    del settled[idx]
            # What judging the settled cells gave (a module edited since this
            # process loaded it, a project past the fingerprint's file cap):
            # no job of theirs will say it. Once each, however many cells
            # gave it; through `warn_best_effort`, so a filter that turns it
            # into an error logs it rather than failing the launch.
            shown: set = set()
            for idx in sorted(settled):
                for w in said[idx]:
                    if (w.category, str(w.message)) not in shown:
                        shown.add((w.category, str(w.message)))
                        warn_best_effort(str(w.message), w.category, stacklevel=3)
            if errors:
                idx, exc = errors[0]
                # The cells are submitted and their jobs decide, so a filter
                # that turns this into an error must not fail the launch:
                # `warn_best_effort` logs it then instead.
                warn_best_effort(
                    f"{len(errors)} of {len(job_overrides)} cells could not "
                    f"be settled before submitting (#{idx}: {exc!r}); they "
                    "are submitted, and their jobs decide as before.",
                    UserWarning,
                    stacklevel=3,
                )
            if environment:
                log.info(
                    f"{environment} of {len(job_overrides)} cells read the "
                    "environment (${oc.env:...}), which their jobs' may hold "
                    "differently: they are submitted, and their jobs decide."
                )
            if settled:
                listed = ", ".join(f"#{n}" for n in sorted(settled))
                log.info(
                    f"{len(settled)} of {len(job_overrides)} cells need no job "
                    f"(left out by sample=, reused or cached): {listed}"
                )
            return settled

        def _submit(self, job_overrides, initial_job_idx, skip=(), sent=None):
            """hydra-submitit-launcher 1.4's `launch()` up to its submission,
            but for the cells in ``skip``, which need no job
            (`tests/test_submitit_launcher.py` pins that body, so a
            plugin release that changes it fails until this is compared).
            When the submission raises, ``sent`` (a `_Sent`) says what it
            had sent, as far as `_sending` can tell.
            1.2.0's differs only in leaving ``python`` out of
            ``specific_init_keys``; its config has no ``python`` field, so
            on 1.2.0 the key changes nothing unless a config adds one."""
            import submitit

            assert self.config is not None

            num_jobs = len(job_overrides)
            assert num_jobs > 0
            params = self.params
            # build executor
            init_params = {"folder": self.params["submitit_folder"]}
            specific_init_keys = {"max_num_timeout", "python"}

            init_params.update(
                **{
                    f"{self._EXECUTOR}_{x}": y
                    for x, y in params.items()
                    if x in specific_init_keys
                }
            )
            init_keys = specific_init_keys | {"submitit_folder"}
            executor = submitit.AutoExecutor(cluster=self._EXECUTOR, **init_params)
            # mushin's: each local job's controller makes its log folder first.
            _make_log_folders_first(executor)

            # specify resources/parameters
            baseparams = set(OmegaConf.structured(_plugin_config.BaseQueueConf).keys())
            params = {
                x if x in baseparams else f"{self._EXECUTOR}_{x}": y
                for x, y in params.items()
                if x not in init_keys
            }
            executor.update_parameters(**params)

            log.info(
                f"Submitit '{self._EXECUTOR}' sweep output dir : "
                f"{self.config.hydra.sweep.dir}"
            )
            sweep_dir = Path(str(self.config.hydra.sweep.dir))
            sweep_dir.mkdir(parents=True, exist_ok=True)
            if "mode" in self.config.hydra.sweep:
                mode = int(str(self.config.hydra.sweep.mode), 8)
                os.chmod(sweep_dir, mode=mode)

            job_params: list[Any] = []
            for idx, overrides in enumerate(job_overrides):
                idx = initial_job_idx + idx
                # mushin's: a cell settled in the driver needs no job.
                if idx in skip:
                    continue
                lst = " ".join(filter_overrides(overrides))
                log.info(f"\t#{idx} : {lst}")
                job_params.append(
                    (
                        list(overrides),
                        "hydra.sweep.dir",
                        idx,
                        f"job_id_for_{idx}",
                        Singleton.get_state(),
                    )
                )

            # mushin's: an array too large for the cluster is refused (#419).
            _refuse_array_past_max(
                self._EXECUTOR, self.params, len(job_params), self._cells_per_job
            )
            # mushin's: what a submission that raises had sent is made out.
            with self._sending(executor, job_params, sent or _Sent()):
                # mushin's: several cells per job (#348).
                if self._cells_per_job > 1:
                    return self._submit_groups(executor, job_params), job_params
                jobs = executor.map_array(self, *zip(*job_params))  # noqa: B905
            # mushin's: a SLURM job has ended when SLURM says so.
            _watch(jobs, _clusters(self.params))
            return jobs, job_params

        @contextlib.contextmanager
        def _sending(self, executor, job_params, sent):
            """Around the submission of ``job_params`` by ``executor``: when
            it raises, make out what it had sent into ``sent`` (a `_Sent`).

            A local job's controller is started one job after another, so a
            submission can raise having started some: mushin's executor
            (`_local_executor`) keeps those it started, in order, one per
            job, and so per cell or per group of cells. A SLURM submission
            is one ``sbatch`` call, of an array or of one job. submitit
            writes its script into the jobs' folder just before it runs
            ``sbatch``: with no new script, nothing was sent; with
            ``sbatch`` refusing the script (it exited with an error), nor
            was anything. Otherwise what was sent is not known (``sbatch``
            killed, or the submission raised once it had returned), nor
            with submitit's own local executor, which keeps nothing."""
            folder = None
            if self._EXECUTOR == "slurm":
                from submitit.core.utils import JobPaths

                folder = JobPaths.get_first_id_independent_folder(
                    self.params["submitit_folder"]
                )
            before = _submission_scripts(folder)
            # From here a job may be sent before the submission raises.
            sent.known = False
            try:
                yield
            except Exception as exc:
                if folder is not None:
                    after = _submission_scripts(folder)
                    sent.known = _sbatch_refused(exc) or (
                        before is not None and after is not None and after <= before
                    )
                else:
                    started = _started_jobs(executor)
                    if started is not None:
                        size = self._cells_per_job
                        groups = [
                            job_params[i : i + size]
                            for i in range(0, len(job_params), size)
                        ]
                        sent.known = True
                        sent.jobs = [
                            job
                            for job, group in zip(started, groups, strict=False)
                            for _ in group
                        ]
                        sent.params = [
                            p for group in groups[: len(started)] for p in group
                        ]
                raise

        def _submit_groups(self, executor, job_params):
            """Submit the cells of ``job_params`` (one per cell, in order) as
            jobs of up to ``cells_per_job`` consecutive cells, in one array,
            each running a `_CellGroup`; return one job per cell, a job's
            `Job` repeated for each of its cells, so the launch file, `_wait`
            and `launch()` stay keyed by cell (#348)."""
            size = self._cells_per_job
            groups = [job_params[i : i + size] for i in range(0, len(job_params), size)]
            jobs = executor.map_array(_CellGroup(self), groups)
            _watch(jobs, _clusters(self.params))
            return [job for job, group in zip(jobs, groups, strict=True) for _ in group]

        def _record_launch(
            self, jobs, job_params, settled=None, job_overrides=(), initial_job_idx=0
        ) -> Path | None:
            """Write the launch file that names ``jobs`` (#345), and return
            its path; None for a task function other than mushin's runner,
            which `show` does not read, and when the file cannot be written:
            it is a view of the queue, and never fails a sweep. Stores
            nothing on the launcher, which every job unpickles.

            With ``settled`` (the returns of the cells the driver settled,
            by job number), the launch is detached (`run(wait=False)`): the
            file also holds what `mushin.collect` needs, each cell's
            overrides (from ``job_overrides``, numbered from
            ``initial_job_idx``), what each settled cell returned,
            submitit's folder, and the sweep dir as resolved here."""
            runner = self.task_function
            run_id = getattr(runner, "run_id", None)
            if not getattr(runner, "_mushin_collects_dead_jobs", False) or not run_id:
                return None
            try:
                import socket

                from submitit.core.utils import JobPaths

                from mushin._jobs import (
                    LaunchCell,
                    SettledCell,
                    record_launch,
                    starts_of,
                )

                detached = settled is not None
                combos = runner.submitted_combos([p[0] for p in job_params])
                # A local job's id is its controller's pid, which the system
                # may give another process once the controller is reaped.
                # Its start tells the two apart, and none of this driver's
                # controllers has been reaped yet: only a wait on its job
                # reaps it.
                ids = [str(job.job_id) for job in jobs]
                starts = (
                    {
                        str(pid): start
                        for pid, start in starts_of(
                            int(i) for i in ids if i.isdigit()
                        ).items()
                    }
                    if self._EXECUTOR == "local"
                    else {}
                )
                cells = [
                    LaunchCell(
                        params[2],
                        str(job.job_id),
                        combo,
                        tuple(params[0]) if detached else None,
                        starts.get(str(job.job_id)),
                    )
                    for job, params, combo in zip(jobs, job_params, combos, strict=True)
                ]
                kept = [
                    SettledCell(
                        num,
                        tuple(job_overrides[num - initial_job_idx]),
                        _settled_value(ret),
                    )
                    for num, ret in sorted((settled or {}).items())
                ]
                # The folder every job's paths start with (its id comes
                # after), as submitit wrote them into the scripts it
                # submitted: the scheduler's record of a job names it, which
                # tells this sweep's jobs from others under a reused id.
                folder = JobPaths.get_first_id_independent_folder(
                    self.params["submitit_folder"]
                )
                root = Path(str(self.config.hydra.sweep.dir))
                return record_launch(
                    root,
                    run_id=run_id,
                    executor=self._EXECUTOR,
                    folder=str(folder),
                    clusters=_clusters(self.params),
                    host=socket.gethostname(),
                    depth=_cell_depth(self.config),
                    cells=cells,
                    # Each task of a job of several writes its cell's record,
                    # so the guard asks about such a job whatever its cells
                    # record (#410).
                    tasks=max((getattr(j, "num_tasks", 1) for j in jobs), default=1),
                    detached=detached,
                    # The template each job's paths come from (`%j` and
                    # all), as submitit made it absolute.
                    submitit_folder=str(
                        Path(str(self.params["submitit_folder"]))
                        .expanduser()
                        .absolute()
                    )
                    if detached
                    else None,
                    settled=kept,
                    # The dir the cells are in, as this process resolved
                    # `hydra.sweep.dir`: collect, in another process, may
                    # resolve an interpolation in it (`${oc.env:...}`) or a
                    # relative one to another dir, or none (review of #414).
                    sweep_dir=str(root.resolve()) if detached else None,
                )
            except Exception as exc:  # noqa: BLE001 - the sweep goes on
                log.warning(
                    "mushin could not record this launch's jobs, so "
                    f"`mushin.show` will not list them as queued: {exc!r}"
                )
                return None

        def _wait(self, jobs, job_params):
            """Every cell's return, in launch order.

            ``jobs`` and ``job_params`` are per cell, in launch order. The
            cells of a job of several (``cells_per_job``, #348) are
            consecutive and share one `Job` object, whose `results()` is
            read once (submitit caches nothing, and waits on a job with no
            result before it raises), and whose outcome stands for each of
            them. Such a job returns a `_GroupReturns`, from which each cell
            takes its own return, as a one-cell job's is its first result:
            loaded from the cell's own pickle, so a return this process
            cannot load (its type comes from a module only the job imports)
            is that cell's error alone, read as a one-cell job's result that
            would not load is. A cell in it with no return of its own comes
            back as a dead job's cell: one that raised (`_Unreturned`) as a
            job that pickled an error in place of its result, one not run
            (or missing) as a job that gave no result.

            For mushin's runner, a job that ended without a result comes
            back as its cell's record says (`_dead_return`), each of its
            cells so: a failed cell, or the result the cell recorded, and the
            later jobs are still waited on. An error that cannot become one
            (a job not known to have ended, or a cell that cannot be
            composed here) is raised once every job has been waited on. Any
            other task function sees the first error at once, as the plugin
            raises it (it never runs several cells per job)."""
            import pickle

            from submitit.core.utils import FailedJobError, UncompletedJobError

            collects = getattr(self.task_function, "_mushin_collects_dead_jobs", False)
            outcomes: dict = {}
            # When the driver first saw each job ended (`_await_files`).
            seen_ended: dict = {}
            returns, unrecorded = [], None
            for job, params in zip(jobs, job_params, strict=True):
                if id(job) not in outcomes:
                    if collects:
                        _await_files(job, jobs, seen_ended)
                    else:
                        _await_run(job, jobs, seen_ended)
                    outcomes[id(job)] = _outcome(job, collects)
                results, error, ended = outcomes[id(job)]
                if results is not None:
                    # The job gave its results, so nothing here may send its
                    # cell down the dead-job path but the cell's own entry.
                    first = results[0]
                    if not isinstance(first, _GroupReturns):
                        several = collects and len(results) > 1
                        returns.append(
                            self._job_return(job, results) if several else first
                        )
                        continue
                    entry = first.get(params[2])
                    ended = True
                    if isinstance(entry, bytes):
                        try:
                            returns.append(pickle.loads(entry))
                            continue
                        except Exception as exc:  # noqa: BLE001 - any load error is this cell's
                            error = exc
                    elif not isinstance(entry, _Unreturned) and entry is not None:
                        # A return held as itself: a job an older mushin's
                        # `_CellGroup` ran (a detached run collected now).
                        returns.append(entry)
                        continue
                    elif entry is not None and entry.why == "raised":
                        error = FailedJobError(entry.text)
                    elif entry is not None:
                        error = UncompletedJobError(entry.text)
                    else:
                        error = UncompletedJobError(
                            f"submitit job {job.job_id} returned nothing for "
                            f"cell #{params[2]}"
                        )
                try:
                    if not ended:
                        # Recording a cell whose job may still run would
                        # overwrite what that job writes.
                        raise error
                    returns.append(self._dead_return(job, params[0], params[2], error))
                except Exception as exc:  # noqa: BLE001 - raised after the loop
                    unrecorded = unrecorded or exc
                    returns.append(None)
            if unrecorded is not None:
                raise unrecorded
            return returns

        def _job_return(self, job, results):
            """The return a job of several tasks of mushin's runner stands
            for: its first task's, unless a task failed (raised: Hydra returns
            that as a FAILED return, or, under ``on_error="nan"``, the runner
            returns its sentinel), when the cell failed: the first failing
            task's, the first task's when it failed. Under ``"nan"`` a FAILED
            one comes back as the runner's failure, as a dead job's does, so
            the sweep goes on. The cell's record is made to agree (#365)."""
            from hydra.core.utils import JobStatus

            from mushin.workflows import _FailedRun

            failed = [r for r in results if _task_failed(r)]
            if not failed:
                return results[0]
            runner = self.task_function
            runner.record_a_failed_task(failed[0], str(job.job_id))
            ret = failed[0]
            if ret.status != JobStatus.COMPLETED and runner.on_error != "raise":
                ret.status = JobStatus.COMPLETED
                ret._return_value = _FailedRun(ret._return_value)
            return ret

        @contextlib.contextmanager
        def _composed(self, overrides, idx, job_id):
            """The JobReturn of the job for ``overrides``, composed as the
            plugin's `__call__` and Hydra's `run_job` compose it
            (`tests/test_submitit_launcher.py` pins the part of `run_job`
            mirrored here), in the driver, with the global HydraConfig set to
            the job's config inside and restored after. ``job_id`` is the
            scheduler's, or ``driver_<n>`` for a cell the driver settles.

            On Hydra 1.4, ``hydra.job.env_set`` is resolved before the Hydra
            config is copied, as `run_job` does there (`_resolve_env_set`).
            1.4's `run_job` also runs the job under the launch's execution
            whitelist, which governs `instantiate`; composing a config calls
            none, so that part is not mirrored."""
            from hydra.core.hydra_config import HydraConfig

            assert self.hydra_context is not None and self.config is not None
            outer = HydraConfig.instance().cfg
            try:
                config = self.hydra_context.config_loader.load_sweep_config(
                    self.config, list(overrides)
                )
                with open_dict(config.hydra.job) as hydra_job:
                    hydra_job.id = job_id
                    config.hydra.job.num = idx
                HydraConfig.instance().set_config(config)
                output_dir = os.path.join(
                    str(OmegaConf.select(config, "hydra.sweep.dir")),
                    str(OmegaConf.select(config, "hydra.sweep.subdir")),
                )
                with read_write(config.hydra.runtime):
                    with open_dict(config.hydra.runtime):
                        config.hydra.runtime.output_dir = os.path.abspath(output_dir)
                HydraConfig.instance().set_config(config)

                ret = JobReturn()
                task_cfg = copy.deepcopy(config)
                with read_write(task_cfg):
                    with open_dict(task_cfg):
                        del task_cfg["hydra"]
                ret.cfg = task_cfg
                hydra_cfg = HydraConfig.instance().cfg
                if _RUN_JOB_RESOLVES_ENV_SET:
                    _resolve_env_set(hydra_cfg.hydra.job.env_set)
                ret.hydra_cfg = copy.deepcopy(hydra_cfg)
                ret.overrides = OmegaConf.to_container(config.hydra.overrides.task)
                # run_job's rule (1.4's exactly; 1.3's also changes into the
                # dir when chdir is unset under version_base < 1.2). mushin
                # sets chdir, so this is the cell dir.
                chdir = config.hydra.job.chdir
                ret.working_dir = output_dir if chdir else os.getcwd()
                yield ret
            finally:
                HydraConfig.instance().cfg = outer

        def _dead_return(self, job, overrides, idx, exc):
            """The JobReturn for a job that ended without a result, with the
            status and value mushin's runner gives it once it has recorded
            the cell (`_TaskRunner.record_dead_cell`)."""
            from hydra.core.utils import JobStatus

            from mushin.workflows import _DeadJob

            runner = self.task_function
            # The summary reads the whole message; the cell keeps a bounded one.
            dead = _DeadJob(
                _bounded(exc, job.paths.folder),
                _summary(job, exc, self.params),
                keepable=_keepable(job, exc),
                job=_entry_of(job),
                unstarted_summary=_summary(job, exc, self.params, unstarted=True),
            )
            with self._composed(overrides, idx, str(job.job_id)) as ret:
                # Inside: the cell's config-group choices come from the
                # HydraConfig the composition set.
                ret.status, ret.return_value = runner.record_dead_cell(ret, dead)
            # The status first: Hydra's getter raises the stored error of a
            # FAILED return (the dead cell under `on_error="raise"`), which
            # escaped `mushin.collect` before it recorded the other launches'
            # cells or forgot the run's launch files, so every collect waited
            # and raised again.
            if ret.status == JobStatus.COMPLETED and isinstance(ret.return_value, dict):
                log.info(
                    f"submitit job {job.job_id} gave no result; its cell's "
                    "record holds one, which stands for it (#345)"
                )
            return ret

    def _run_job_resolves_env_set() -> bool:
        """Whether Hydra's `run_job` resolves `hydra.job.env_set` in place
        before it copies the Hydra config, as 1.4's does (a job's
        `.hydra/hydra.yaml` holds the values; 1.3 copies them as written).
        No API marks it, so it goes by version: the resolve arrived in
        1.4.0.dev6, so 1.4.0.dev1 to dev5 copy as 1.3 does.
        `tests/test_submitit_launcher.py` checks this against each `run_job`
        it knows, so a release that changes it fails there."""
        import hydra

        version = hydra.__version__
        if re.fullmatch(r"1\.4\.0\.dev[1-5]", version):
            return False
        major, minor = (int(n) for n in re.findall(r"\d+", version)[:2])
        return (major, minor) >= (1, 4)

    _RUN_JOB_RESOLVES_ENV_SET = _run_job_resolves_env_set()

    def _resolve_env_set(env_set) -> None:
        """Resolve ``hydra.job.env_set`` in place, as Hydra 1.4's `run_job`
        does before it copies the Hydra config, so a cell the driver settles
        gets the ``.hydra/hydra.yaml`` its job would write. All or nothing,
        and not at all when a value reads the environment
        (``${oc.env:...}``, which the job's may hold differently) or cannot
        be resolved here: then they stay as written, as on Hydra 1.3, and
        the runner, which reads that text (`_reads_environment`), leaves
        such a cell to its job."""
        from mushin.workflows import _ENV_READ

        if not OmegaConf.is_dict(env_set):
            return
        written = OmegaConf.to_container(env_set, resolve=False)
        if any(isinstance(v, str) and _ENV_READ.search(v) for v in written.values()):
            return
        try:
            values = OmegaConf.to_container(env_set, resolve=True)
        except Exception:  # noqa: BLE001 - its job resolves them
            return
        with read_write(env_set):
            for key, value in values.items():
                env_set[key] = value

    #: The script each `submitit_local` job's controller runs in place of
    #: submitit's `submitit.local._local`: submitit's own controller, which
    #: first makes the folder its job's logs go in (`_controller`). Run by
    #: its path, so a job's process needs only submitit importable, as with
    #: submitit's own; by its module name, it would need this package too,
    #: which a driver may reach through a path its jobs do not inherit (then
    #: the job's own error, in its log, says so).
    _CONTROLLER = str(Path(__file__).resolve().with_name("_controller.py"))

    #: The submitit code that `_start_controller` and `_LocalExecutor` copy,
    #: and that `_controller` runs as submitit's own entry does, by the digest
    #: of its code lines: `start_controller`, `LocalExecutor._submit_command`,
    #: `Controller.__init__`, `Controller.start_tasks` and the
    #: `submitit.local._local` module. Where the installed submitit's differs,
    #: its own controller runs, as before (`_local_executor`).
    _COPIED_CONTROLLER_CODE = {
        # submitit 1.5.1 to 1.5.4. 1.5.0 and older start a controller without
        # `setup`, so the copies would differ from theirs.
        (
            "df91a9e3f824a7b8466ae2711814c2d06900c96dc203b5202c8fb7050b1075c6",
            "ab3ec17a5ae5e41e33b74a617dd96bbe60462c3e849b36f8d59d10f73c9441ee",
            "24e61e5cd87bbe614c6894fcd4dd2394b3069fb23a4df76c59c3aef08fc37130",
            "7eab47e306487d2a77633a40b2297ec591871702febc5f8b77ce8c872ce24867",
            "43fa843d8acb3c8b0ecda65be4e5ba69c0dbe2bfbe47c047ca3593166643df8e",
        ),
    }

    def _code_digest(obj) -> str:
        """The sha256 of ``obj``'s source, its code lines only, so a
        reformat or a comment does not change it."""
        import hashlib
        import inspect

        code = "\n".join(
            line.strip()
            for line in inspect.getsource(obj).splitlines()
            if line.strip() and not line.strip().startswith("#")
        )
        return hashlib.sha256(code.encode()).hexdigest()

    def _start_controller(
        folder,
        command,
        tasks_per_node=1,
        cuda_devices="",
        timeout_min=5.0,
        signal_delay_s=30,
        stderr_to_stdout=False,
        setup=(),
    ):
        """submitit's `start_controller`, but for what it runs
        (`_CONTROLLER`); `tests/test_submitit_launcher.py` holds it to
        submitit's."""
        env = dict(os.environ)
        env.update(
            SUBMITIT_LOCAL_NTASKS=str(tasks_per_node),
            SUBMITIT_LOCAL_COMMAND=command,
            SUBMITIT_LOCAL_TIMEOUT_S=str(int(60 * timeout_min)),
            SUBMITIT_LOCAL_SIGNAL_DELAY_S=str(int(signal_delay_s)),
            SUBMITIT_LOCAL_NODEID="0",
            SUBMITIT_LOCAL_JOB_NUM_NODES="1",
            SUBMITIT_STDERR_TO_STDOUT="1" if stderr_to_stdout else "",
            SUBMITIT_EXECUTOR="local",
            CUDA_VISIBLE_DEVICES=cuda_devices,
            SUBMITIT_LOCAL_WITH_SHELL="1" if setup else "",
        )
        proc_cmd = [sys.executable, _CONTROLLER, str(folder)]
        need_shell = bool(setup)
        if need_shell:
            proc_cmd = " && ".join(list(setup) + [shlex.join(proc_cmd)])
        process = subprocess.Popen(proc_cmd, shell=need_shell, env=env)
        return process

    @functools.cache
    def _local_executor():
        """submitit's `LocalExecutor`, but each job's controller is
        `_controller`, which makes its job's log folder before it opens a
        log there; None where the installed submitit is not the one copied
        here, or its source cannot be read, so its own controller runs.

        submitit's executor starts a job's controller (`_submit_command`)
        and only then makes that folder, where it moves the job's pickle,
        while the controller opens its log files there at once: a
        controller that comes first dies of FileNotFoundError before its
        task starts, and the cell fails. On a loaded machine it does
        (submitit 1.5.4). When submitit makes the folder first, drop this,
        `_controller` and `_make_log_folders_first`."""
        import importlib

        from submitit.local import local

        try:
            installed = tuple(
                _code_digest(code)
                for code in (
                    local.start_controller,
                    local.LocalExecutor._submit_command,
                    local.Controller.__init__,
                    local.Controller.start_tasks,
                    importlib.import_module("submitit.local._local"),
                )
            )
        except (OSError, TypeError):  # no source to compare: submitit's own
            return None
        if installed not in _COPIED_CONTROLLER_CODE:
            return None

        class _LocalExecutor(local.LocalExecutor):
            def _submit_command(self, command):
                """submitit's, but its controller is `_start_controller`'s."""
                ntasks = self.parameters.get("tasks_per_node", 1)
                n_gpus = self.parameters.get("gpus_per_node", 0)
                visible_gpus = self.parameters.get("visible_gpus", ())
                gpus = range(n_gpus) if visible_gpus == () else visible_gpus[:n_gpus]
                process = _start_controller(
                    folder=self.folder,
                    command=command,
                    tasks_per_node=ntasks,
                    cuda_devices=",".join(str(k) for k in gpus),
                    timeout_min=self.parameters.get("timeout_min", 2.0),
                    signal_delay_s=self.parameters.get("signal_delay_s", 30),
                    stderr_to_stdout=self.parameters.get("stderr_to_stdout", False),
                    setup=self.parameters.get("setup", ()),
                )
                # Returned as built: bound to a name, it would read to
                # tests/test_upstream_internals.py's scan as every `job` here.
                # Kept as started, for a submission that raises after it
                # (`_MushinSubmititMixin._sending`).
                return _started(
                    self,
                    local.LocalJob(
                        folder=self.folder,
                        job_id=str(process.pid),
                        process=process,
                        tasks=list(range(ntasks)),
                    ),
                )

        return _LocalExecutor

    #: The jobs each of `_local_executor`'s executors has started, in
    #: order, kept here rather than on submitit's object; an executor is
    #: built for one submission, and its entry goes with it.
    _STARTED: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()

    def _started(executor, job):
        """Keep ``job``, which ``executor`` (`_local_executor`'s) has just
        started; return it."""
        _STARTED.setdefault(executor, []).append(job)
        return job

    def _started_jobs(executor) -> list | None:
        """The jobs a `submitit_local` launch's executor has started, in
        order (`_started`), none if it started none; None where its
        executor is submitit's own, which keeps none (`_local_executor`)."""
        inner = executor._executor
        mine = _local_executor()
        if mine is None or type(inner) is not mine:
            return None
        return list(_STARTED.get(inner, ()))

    class _Sent:
        """What a submission that raised had sent, as `_sending` makes it
        out: ``known`` while ``jobs`` (one per cell, the cell's job, with
        the cell's ``params``) is all it sent. Known and empty until the
        sending section starts (a failure before it, building the
        executor or the sweep dir, sent nothing); not known from then
        until `_sending` has made out what was sent."""

        def __init__(self) -> None:
            self.known = True
            self.jobs: list = []
            self.params: list = []

    def _submission_scripts(folder) -> frozenset | None:
        """The names of the scripts submitit has written into ``folder`` to
        send with ``sbatch`` (``.submission_file_<uuid>.sh``, kept there as
        a link once sent); none without a folder, or before it is made;
        None where it cannot be listed, so nothing is concluded from it.
        Listed with `os.listdir`, which raises where `Path.glob` may pass
        an error over in silence."""
        if folder is None:
            return frozenset()
        try:
            names = os.listdir(folder)
        except FileNotFoundError:
            return frozenset()
        except OSError:
            return None
        return frozenset(n for n in names if n.startswith(".submission_file_"))

    # What an ``sbatch`` that lost its controller mid-call writes before it
    # exits with an error, though the controller may have queued the job
    # ("Socket timed out on send/recv operation", "Zero Bytes were
    # transmitted or received"): such an error does not say that nothing
    # was sent.
    _SBATCH_UNSURE = re.compile(
        r"timed out|zero bytes|socket|connection|communication", re.IGNORECASE
    )

    def _sbatch_refused(exc) -> bool:
        """Whether ``exc`` is submitit's error for an ``sbatch`` that exited
        with an error, having queued nothing: one whose error names no lost
        connection to the controller (`_SBATCH_UNSURE`), and not one that
        submitit killed."""
        from submitit.core.utils import FailedJobError

        cause = exc.__cause__
        if not (
            isinstance(exc, FailedJobError)
            and isinstance(cause, subprocess.CalledProcessError)
        ):
            return False
        return not _SBATCH_UNSURE.search(str(cause.stderr or ""))

    def _forget_sending(path) -> None:
        """Remove a sending record (`mushin._jobs.forget_sending`);
        nothing for a launch that wrote none."""
        if path is not None:
            from mushin._jobs import forget_sending

            forget_sending(path)

    def _make_log_folders_first(executor) -> None:
        """Give a `submitit_local` launch's executor `_local_executor`'s
        jobs, whose controllers make their log folders first. The executor
        is otherwise submitit's own, its state kept as built."""
        mine = _local_executor() if executor.cluster == "local" else None
        if mine is not None:
            executor._executor.__class__ = mine

    # The longest a waiting driver goes without asking sacct about its jobs
    # (`_slurm_watcher`). submitit's watcher asks at 2, 4, 8 ... seconds
    # after the launch, then at most every `delay_s`; its `SlurmJob`'s is
    # 600, so a job that died without a result (killed at its time limit,
    # past its memory, cancelled) was seen up to ten minutes after it ended,
    # and a sweep whose last job died so returned that late. A minute is
    # submitit's own default, and the pace its `wait()` documents: one
    # sacct call for all of a launch's jobs. A job that wrote its result is
    # seen within a second either way (its file).
    _SACCT_EVERY_S = 60

    @functools.cache
    def _slurm_watcher():
        """submitit's sacct reader, `SlurmInfoWatcher`, but a job is done
        only once it has ended by mushin's rule (`mushin._jobs.slurm_ended`),
        as `collect` judges it, not submitit's: that takes every state but a
        few for an end, SUSPENDED (gang scheduling, suspend preemption),
        RESIZING and REQUEUE_HOLD among them, so a waiting driver recorded
        the cell of a job that then resumed as failed, and forgot the
        launch, while the job went on to write the cell. And it never takes
        PREEMPTED for one, which a job ended by preemption keeps for good,
        so the driver waited on such a job forever. submitit's own
        `done()`, `wait()` and `results()` read the watcher, so all of them
        wait by this rule, and submitit asks sacct about a job until it
        has ended by it: it stops asking about one it takes as done.

        It asks sacct of the clusters the jobs were sent to (``clusters``):
        submitit's asks of the default cluster alone, which lists no job of
        another, so each read UNKNOWN for good, and the driver waited
        forever on one that had ended. Where sacct lists a job's id more
        than once (on two of those clusters), the job reads as a row that
        has not ended, where submitit kept the last, which could be another
        job's that had ended while this one ran."""
        from submitit.slurm.slurm import SlurmInfoWatcher

        class _SlurmWatcher(SlurmInfoWatcher):
            def __init__(self, clusters=None):
                super().__init__(delay_s=_SACCT_EVERY_S)
                self.clusters = clusters
                # Each job's verdict, with the sacct answer it was reached
                # on: a PREEMPTED one asks scontrol once per answer, not on
                # each of submitit's polls.
                self.verdicts: dict = {}
                # The controller's answers about the arrays of jobs sacct
                # does not list, kept a few seconds (`slurm_ended`).
                self.answers: dict = {}
                # The arrays sacct's latest answer lists a row of
                # (`read_info`), and the jobs of such arrays it did not list
                # (`get_info`).
                self.listed: set | None = None
                self.answered: dict = {}
                self.unlisted: set = set()
                # The state the controller showed each job sacct does not
                # list in, when it took that job for ended (`get_state`).
                self.ended_as: dict = {}

            def _make_command(self):
                # submitit's sacct command (None when no job is left to ask
                # about), told the jobs' clusters, which sacct takes as a
                # comma list; at its end, where sacct reads an option as
                # anywhere. submitit has no public seam for the command.
                command = SlurmInfoWatcher._make_command(self)
                if command is None or self.clusters is None:
                    return command
                return [*command, f"--clusters={self.clusters}"]

            def read_info(self, string):
                # Asked of several clusters, sacct lists a job once on each
                # that holds a job of its id, and clusters that are not
                # federated give out ids apart: submitit keeps the row it
                # reads last, which may be a stranger's job that has ended
                # while the sweep's runs. A job takes a row that has not
                # ended instead (by `slurm_state_ended`, no question asked
                # here; a PREEMPTED one then asks the controller of each
                # cluster), so a stranger's job only delays the verdict;
                # where every row has ended, the one submitit keeps. Each
                # row is read by submitit, so a row is the job or task it
                # names (`100_1`, each task `100_[1-3]` names), and a step
                # (`100_1.batch`) is none.
                from mushin._jobs import slurm_state_ended

                if not isinstance(string, str):
                    string = string.decode()
                header, *rows = string.splitlines() or [""]
                info: dict = {}
                for row in rows:
                    for job_id, stats in super().read_info(f"{header}\n{row}").items():
                        kept = info.get(job_id)
                        if (
                            kept is None
                            or slurm_state_ended(kept.get("State", ""))
                            or not slurm_state_ended(stats.get("State", ""))
                        ):
                            info[job_id] = stats
                self.listed = {job_id.partition("_")[0] for job_id in info}
                self.answered = info
                return info

            def get_info(self, job_id, mode="standard"):
                # submitit keeps the last row sacct gave a job and only adds
                # the rows of each new answer, so a job sacct stops listing
                # kept its last row for good: a task of an array cancelled
                # while it was pending, which sacct listed among the
                # array's pending tasks (`100_[2-3%1]`) and then lists
                # nowhere, read PENDING, and a driver waiting on it waited
                # for good. sacct lists every task of an array it is asked
                # about, so a job of an array sacct's latest answer lists a
                # row of, which that answer does not list, has no row: it
                # reads UNKNOWN, which `slurm_ended` asks the controller
                # about. A job whose array that answer lists no row of (it
                # was not asked about, each of its jobs having ended, or
                # gave no answer) keeps what it read.
                info = super().get_info(job_id, mode=mode)
                if self.listed is not None:
                    if job_id in self.answered:
                        self.unlisted.discard(job_id)
                    elif job_id.partition("_")[0] in self.listed:
                        self.unlisted.add(job_id)
                return {} if job_id in self.unlisted else info

            def get_state(self, job_id, mode="standard"):
                # A job sacct does not list reads UNKNOWN, which a dead
                # cell's error then named where accounting is off, though
                # the controller showed it CANCELLED, TIMEOUT or
                # OUT_OF_MEMORY when it was taken for ended: that state.
                state = super().get_state(job_id, mode=mode)
                if state == "UNKNOWN" and self.ended_as.get(job_id):
                    return self.ended_as[job_id]
                return state

            def is_done(self, job_id, mode="standard"):
                from mushin._jobs import slurm_ended, unlisted_end_state

                info = self.get_info(job_id, mode=mode)
                seen = self.verdicts.get(job_id)
                if seen is not None and seen[1] and not info:
                    # A job sacct does not list, once ended, has ended for
                    # good: the controller is not asked again, so a later
                    # failure to answer does not keep it waited on.
                    return True
                if seen is None or seen[0] is not info:
                    state = info.get("State") or "UNKNOWN"
                    seen = (
                        info,
                        slurm_ended(state, job_id, self.clusters, self.answers),
                    )
                    self.verdicts[job_id] = seen
                    if seen[1] and state == "UNKNOWN":
                        # The answer the verdict was reached on, kept.
                        self.ended_as[job_id] = unlisted_end_state(
                            job_id, self.clusters, self.answers
                        )
                return seen[1]

        return _SlurmWatcher

    def _watch(jobs, clusters) -> None:
        """Have the SLURM jobs among ``jobs`` (and each of their tasks) read
        their state through one `_slurm_watcher` for them all; ``clusters``
        is where they were sent (`_clusters`), None for the default
        cluster. Any other job is left as it is."""
        from submitit.slurm.slurm import SlurmJob

        slurm = {id(job): job for job in jobs if isinstance(job, SlurmJob)}
        if not slurm:
            return
        watcher = _slurm_watcher()(clusters)
        for job in slurm.values():
            for task in (job, *job._sub_jobs):
                task.watcher = watcher
            watcher.register_job(str(job.job_id))

    def _outcome(job, collects):
        """A job's ``(results, error, ended)``: its results, or the error
        reading them raised and whether submitit knows the job has ended.
        Any task function but mushin's runner gets the error raised, as the
        plugin raises it."""
        from submitit.core.utils import FailedJobError, UncompletedJobError

        try:
            return job.results(), None, True
        except (UncompletedJobError, FailedJobError) as exc:
            # submitit raises these once the job has ended (a SLURM job's
            # end read by `_slurm_watcher`).
            if not collects:
                raise
            return None, exc, True
        except Exception as exc:  # e.g. an unreadable result
            if not collects:
                raise
            return None, exc, _ended(job)

    def _refuse_no_time_before_signal(executor: str, params, environ=None) -> None:
        """Refuse a time limit that ends before a job can run (#419).

        SLURM sends submitit's timeout signal (``--signal=USR2@<delay>``,
        ``signal_delay_s``: 120 by the plugin's default) that many seconds
        before the job's time limit, and submitit reads it as the job timing
        out. With a delay of the whole limit or more, SLURM signals each job
        as it starts: its cell fails before its task runs ("timed-out too
        many times"), or, with ``max_num_timeout``, the job is requeued until
        its timeouts run out, so `timeout_min` of 1 or 2 fails every cell.
        The limit judged is the one sbatch applies: ``SBATCH_TIMELIMIT``,
        else a ``time`` in ``additional_parameters``, else `timeout_min`
        (0 asks SLURM for no limit, which is never signalled). Nothing is
        judged when the signal is set elsewhere (``signal`` in
        ``additional_parameters``, ``SBATCH_SIGNAL``), or the limit is not
        one of SLURM's formats (sbatch then refuses it).

        A local job (signalled 30 s before its limit) is killed when its
        limit ends, so `timeout_min` of 0 or less kills it as it starts."""
        from mushin._slurm import _requested_minutes

        environ = os.environ if environ is None else environ
        if executor == "local":
            minutes = params.get("timeout_min")
            if isinstance(minutes, (int, float)) and minutes <= 0:
                raise ValueError(
                    f"timeout_min={minutes!r} gives each submitit_local job no "
                    "time: a local job is killed when its time limit ends, so "
                    "it would be killed as it starts. Give timeout_min a whole "
                    "number of minutes >= 1."
                )
            return
        if executor != "slurm":
            return
        extra = {
            str(key).replace("-", "_"): value
            for key, value in (params.get("additional_parameters") or {}).items()
        }
        if "signal" in extra or environ.get("SBATCH_SIGNAL"):
            return
        delay = params.get("signal_delay_s")
        if not isinstance(delay, (int, float)) or isinstance(delay, bool):
            return
        if environ.get("SBATCH_TIMELIMIT"):
            text = environ["SBATCH_TIMELIMIT"]
            source = f"SBATCH_TIMELIMIT={text!r} in this environment"
        elif extra.get("time") is not None:
            text = str(extra["time"])
            source = f"time={text!r} in additional_parameters"
        else:
            text = str(params.get("timeout_min"))
            source = f"timeout_min={params.get('timeout_min')!r}"
        minutes = _requested_minutes(text)
        if minutes is None or minutes * 60 > delay:
            return
        raise ValueError(
            f"signal_delay_s={delay!r} leaves no time before the job's time "
            f"limit ({source}, {round(minutes * 60)} s): SLURM sends submitit's "
            f"timeout signal (--signal=USR2@{delay}) {delay} s before the "
            "limit, so it would signal each job as it starts, and the job's "
            "cells would fail before their task ran ('timed-out too many "
            "times'), or, with max_num_timeout, the job would be requeued "
            "until its timeouts ran out. Raise timeout_min, or lower "
            "signal_delay_s in launcher_config; leave the task time to "
            "checkpoint, and note that SLURM may send the signal up to 60 s "
            "early."
        )

    # `_refuse_array_past_max`'s default: the cluster's limit, read when
    # needed.
    _UNREAD: Any = object()

    def _refuse_array_past_max(
        executor: str, params, cells: int, per_job: int, limit=_UNREAD
    ) -> None:
        """Refuse to send ``cells`` cells to SLURM, ``per_job`` to a job,
        when their jobs make an array larger than the cluster's
        ``MaxArraySize`` (``limit``; read from `scontrol` when not given),
        before anything is sent (#419).

        submitit sends a launch's jobs as one array, of task ids 0 to the
        number of jobs less one, which sbatch refuses when that passes
        ``MaxArraySize`` with only "Invalid job array specification", naming
        neither the limit nor ``cells_per_job``, which brings the jobs under
        it. A single job is no array. Nothing is judged when the limit
        cannot be read, or the jobs go to another cluster (``--clusters``),
        whose limit this one's `scontrol` does not report."""
        if executor != "slurm" or cells < 1:
            return
        jobs = math.ceil(cells / per_job)
        if jobs < 2 or _clusters(params) is not None:
            return
        if limit is _UNREAD:
            from mushin._slurm import max_array_size

            limit = max_array_size()
        if limit is None or jobs <= limit:
            return
        # The fewest cells a job may hold for the jobs to fit: all of them,
        # one job, where the cluster takes no array.
        need = math.ceil(cells / limit) if limit > 0 else cells
        fits = (
            f"{need} or more, which runs them in {math.ceil(cells / need)} jobs"
            if math.ceil(cells / need) > 1
            else f"{need}, which runs them in one job"
        )
        holds = f"holds at most {limit} jobs" if limit > 0 else "takes no job array"
        raise ValueError(
            f"this launch sends {cells} cells to SLURM as {jobs} jobs, one job "
            f"array, but an array here {holds} (MaxArraySize={limit}, "
            "`scontrol show config`): sbatch would refuse it ('Invalid job "
            "array specification'). Nothing was sent. Give each job more "
            "cells with cells_per_job in launcher_config (`mushin.slurm(..., "
            f"cells_per_job=...)`): {fits}. Or sweep fewer cells per run()."
        )

    def _requeue_for_timeouts(executor: str, params, environ=None) -> None:
        """Submit each SLURM job with ``--requeue`` when ``max_num_timeout``
        asks submitit to requeue it at its time limit (#419).

        submitit requeues a timed-out job with ``scontrol requeue``, which a
        cluster whose ``JobRequeue`` is 0 refuses for a job submitted without
        ``--requeue`` ("Requested operation is presently disabled"): the cell
        the job was running failed with that command's error, and the job
        went on, never requeued, until SLURM ended it. Under SLURM's default
        (``JobRequeue=1``) a job can be requeued anyway, so the flag changes
        nothing there. Sets ``requeue`` in ``params``'
        ``additional_parameters`` (the launcher's own copy), unless the
        config gives it. One that forbids the requeue (``no_requeue``, or
        ``SBATCH_NO_REQUEUE`` in this environment, which sbatch reads over
        the script's lines, whatever its value) is refused."""
        environ = os.environ if environ is None else environ
        timeouts = params.get("max_num_timeout")
        if (
            executor != "slurm"
            or isinstance(timeouts, bool)
            or not isinstance(timeouts, int)
            or timeouts < 1
        ):
            return
        extra = dict(params.get("additional_parameters") or {})
        given = {str(key).replace("-", "_"): value for key, value in extra.items()}
        # submitit writes `True` as a bare `--no-requeue`; any other value
        # as `--no-requeue=<value>`, which sbatch refuses on its own.
        if given.get("no_requeue") is True:
            forbidden = "no_requeue=True in additional_parameters"
        elif "SBATCH_NO_REQUEUE" in environ:
            forbidden = "SBATCH_NO_REQUEUE in this environment"
        else:
            if "requeue" not in given:
                params["additional_parameters"] = {**extra, "requeue": True}
            return
        raise ValueError(
            f"max_num_timeout={timeouts} has submitit requeue a job at its "
            f"time limit, which {forbidden} forbids: SLURM would refuse the "
            "requeue, and the cell the job was running would fail. Drop one "
            "of them; with max_num_timeout=0, a job at its time limit fails "
            "the cell it was running and goes on to its next one."
        )

    def _tasks_per_job(params) -> int:
        """How many tasks a launcher config gives each job: ``tasks_per_node``
        times ``nodes``, each 1 when absent or unreadable. An ``ntasks`` in
        ``additional_parameters`` is not seen."""

        def count(name: str) -> int:
            try:
                return max(int(params.get(name) or 1), 1)
            except (TypeError, ValueError):
                return 1

        return count("tasks_per_node") * count("nodes")

    def _entry_of(job) -> dict | None:
        """The job's id and log folder for its cell's record (#345); None
        when submitit cannot give them."""
        try:
            return {"job_id": str(job.job_id), "logs": str(job.paths.folder)}
        except Exception:  # noqa: BLE001 - the record names no job
            return None

    def _waiting_on(launch, executor):
        """While its body runs, from before a local launch's jobs are sent
        to the end of the driver's wait on them, hold the lock that tells
        `show` the driver still waits, though each job's process may have
        exited (`mushin._jobs.waiting_on`); ``launch`` is the launch file
        the driver will write (`_planned_launch`). A SLURM launch needs
        none: its jobs are never judged by their processes."""
        if launch is None or executor != "local":
            return contextlib.nullcontext()
        from mushin._jobs import waiting_on

        return waiting_on(launch)

    def _forget(launch) -> None:
        """Remove a launch's file, once its jobs are known to have ended;
        nothing for a launch that wrote none."""
        if launch is not None:
            from mushin._jobs import forget_launch

            forget_launch(launch)

    # The processes of the local jobs a detached launch left running: dropped
    # while its child runs, a `Popen` warns (a ResourceWarning, an error
    # under `-W error`) at whatever moment it is collected. Held instead, and
    # reaped once exited at the next detached launch, so a long-lived driver
    # (a notebook) does not gather zombies; until then an exited one is a
    # zombie, which `mushin._jobs` counts as ended. Hydra's plugin scan
    # executes this module again in its own namespace (on every Hydra state
    # swap, as collect's), so the list there is kept, not replaced.
    _HELD: list = globals().setdefault("_HELD", [])

    def _hold(jobs) -> None:
        _HELD[:] = [p for p in _HELD if p.poll() is None]
        _HELD.extend(
            p for p in (getattr(job, "_process", None) for job in jobs) if p is not None
        )

    def _pending_return(job):
        """The return of a cell whose job a detached launch left running."""
        from hydra.core.utils import JobStatus

        from mushin.workflows import _Pending

        ret = JobReturn()
        ret.status = JobStatus.COMPLETED
        ret.return_value = _Pending(str(job.job_id))
        return ret

    def _settled_value(ret) -> str:
        """What the driver settled a cell with, as a launch file records it
        (`mushin._jobs.SETTLED_VALUES`)."""
        from mushin.workflows import _SkippedRun

        value = ret.return_value
        if isinstance(value, _SkippedRun):
            return "skipped"
        return "none" if value is None else "metrics"

    def _refuse_another_sweeper(config) -> None:
        """`run(wait=False)` checks the sweeper it is given; this is for one
        a config's defaults list chooses. Only the basic sweeper submits
        every cell at once: another chooses its next batch from the last
        one's results, which a detached launch does not have."""
        from mushin.workflows import _BASIC_SWEEPER

        target = OmegaConf.select(config, "hydra.sweeper._target_")
        if target != _BASIC_SWEEPER:
            raise ValueError(
                f"`wait=False` needs Hydra's basic sweeper, and this sweep's is "
                f"{target!r}: another sweeper chooses its next cells from the "
                "results of the last, which are not there until the jobs end."
            )

    def rebuild_jobs(launch) -> list:
        """The submitit jobs of a detached ``launch`` (`mushin._jobs.Launch`),
        one per job, in the order its cells first name them, rebuilt from
        their ids as submitit builds them, with the launch's tasks per job:
        their paths, results and logs are the jobs'. The cells of a job of
        several (``cells_per_job``, #348) all name its one id, and it is
        rebuilt once: collect counts, asks the scheduler about and reads
        each job once, and `collect_launch` hands its one object to each of
        its cells, as `_wait` takes them. A SLURM job reads its state
        through the launch's own sacct reader (`_watch`), as the driver's
        jobs did. A rebuilt local job has no process to poll, so whether it
        has ended is told by its pid (`mushin._jobs`)."""
        if launch.executor == "slurm":
            from submitit.slurm.slurm import SlurmJob as job_class
        else:
            from submitit.local.local import LocalJob as job_class
        tasks = range(launch.tasks)
        jobs = [
            job_class(folder=launch.submitit_folder, job_id=job_id, tasks=tasks)
            for job_id in dict.fromkeys(cell.job_id for cell in launch.cells)
        ]
        _watch(jobs, launch.clusters)
        return jobs

    def slurm_states(jobs) -> list:
        """Each SLURM job's state (of ``jobs``, from `rebuild_jobs`) from
        one sacct call for them all, through the reader `_wait` then waits
        by (`_slurm_watcher`): ``"ENDED"`` for a job each of whose tasks
        wrote its result, unless SLURM runs it again after the run that
        wrote it, or may yet (`_rerun_of`: then the state the controller
        shows it in), or that has ended by `mushin._jobs.slurm_ended`, else
        sacct's state for it. A state sacct does not give (it failed, or
        does not list the job) is ``"UNKNOWN"``."""
        for watcher in {id(job.watcher): job.watcher for job in jobs}.values():
            watcher.update()
        states = []
        for job in jobs:
            tasks = list(job._sub_jobs) or [job]
            if all(task.paths.result_pickle.exists() for task in tasks):
                rerun = _rerun_of(job)
                states.append("ENDED" if rerun is None else rerun[0])
            elif job.watcher.is_done(job.job_id, mode="cache"):
                states.append("ENDED")
            else:
                states.append(job.watcher.get_state(job.job_id, mode="cache"))
        return states

    def _refresh(folders) -> bool:
        """Refresh a network filesystem's view of ``folders``, as submitit
        does (a chmod to the mode each has); whether one refused it
        (PermissionError, a folder another user owns), which leaves that
        view as it was."""
        refused = False
        for folder in folders:
            try:
                folder.chmod(folder.stat().st_mode)
            except PermissionError:
                refused = True
            except OSError:
                pass
        return refused

    def _file_wait(tasks) -> float:
        """How long submitit waits for the result files of ``tasks``: their
        `_results_timeout_s` (submitit's own; `tests/test_submitit_local.py`
        pins it), the longest of theirs, doubled when a folder of theirs
        cannot be refreshed, as submitit doubles it then."""
        timeout = max(t._results_timeout_s for t in tasks)
        return 2 * timeout if _refresh({t.paths.folder for t in tasks}) else timeout

    def await_results(jobs) -> None:
        """Wait once for the result files of ``jobs`` (all ended) that are
        not there yet, as long as submitit waits for one, then have each job
        read its result at once. submitit waits for each job's file in
        turn, for a filesystem slow to show it, so a sweep whose every job
        died (one that cannot import its task, say) would keep collect for
        that long per job; one shared wait covers a slow filesystem as
        well."""
        import time

        tasks = [task for job in jobs for task in (list(job._sub_jobs) or [job])]
        missing = [t for t in tasks if not t.paths.result_pickle.exists()]
        if missing:
            deadline = time.monotonic() + _file_wait(missing)
            while missing and time.monotonic() < deadline:
                time.sleep(0.5)
                _refresh({t.paths.folder for t in missing})
                missing = [t for t in missing if not t.paths.result_pickle.exists()]
        for job in jobs:
            for task in (job, *job._sub_jobs):
                task._results_timeout_s = 0

    def _run_file(paths) -> Path:
        """The file in which a run of a submitit job's task (``paths``, its
        `JobPaths`) records which run of the job it is (`_begin_run`), next
        to its result file: ``<job>_<task>_run.txt``."""
        result = paths.result_pickle
        return result.with_name(f"{result.name.removesuffix('result.pkl')}run.txt")

    def _begin_run() -> None:
        """In a SLURM job submitit runs, remove the result file a run of the
        job SLURM then requeued may have left, then record which run of the
        job this is (`_run_file`): SLURM's count of its requeues,
        ``SLURM_RESTART_COUNT`` (unset, 0, in its first run). A waiting
        driver, or `collect`, takes the job's result file for its result
        once the controller shows the run its run file names ended, and the
        job not requeued since (`_rerun_of`, #419). The result is removed
        before the run is recorded, so a result next to a run file was
        written by that run or a later one. Nothing outside such a job, nor
        where the file cannot be removed: the run file then names the run
        before this one, and a driver waits for this run to end before it
        reads the result."""
        if os.environ.get("SUBMITIT_EXECUTOR") != "slurm":
            return
        import submitit

        try:
            paths = submitit.JobEnvironment().paths
        except (RuntimeError, KeyError):  # not in a submitit job after all
            return
        run = os.environ.get("SLURM_RESTART_COUNT") or "0"
        path = _run_file(paths)
        aside = path.with_name(f"{path.name}.{os.getpid()}.tmp")
        try:
            paths.result_pickle.unlink(missing_ok=True)
            aside.write_text(run, encoding="utf-8")
            os.replace(aside, path)
        except OSError as exc:
            with contextlib.suppress(OSError):
                aside.unlink(missing_ok=True)
            log.warning(
                f"mushin: could not record run {run} of this job in {path} "
                f"({exc!r}): a driver waiting on the job reads its result "
                "once the job has ended"
            )

    def _runs_written(job) -> tuple:
        """For each task of ``job``: whether its result file is there, and
        the run of the job its run file names (`_run_file`; None where it
        has none, or one that does not read as a run), read before the
        result is looked for, so a result found is that run's or a later
        one's (`_begin_run` removes the result before it writes the run)."""
        written = []
        for task in list(job._sub_jobs) or [job]:
            try:
                text = _run_file(task.paths).read_text(encoding="utf-8").strip()
            except (OSError, UnicodeDecodeError):  # none, or not readable
                text = ""
            run = int(text) if text.isdigit() else None
            written.append((task.paths.result_pickle.exists(), run))
        return tuple(written)

    def _rerun_of(job) -> tuple | None:
        """Where SLURM runs ``job`` again after the run that wrote its
        result, or may yet (#419): the state the controller shows the job
        in (`mushin._jobs.slurm_reruns`, asked about the earliest run a
        task's result was written by), whether SLURM has requeued it since
        that run (False: that run still goes), and what its tasks had
        written (`_runs_written`). None where the result stands: a job not
        of SLURM, with no result written, or none next to a run file (a job
        an older mushin sent, or one whose run could not be recorded); one
        whose accounting, as its watcher last read it, shows it ended (a
        requeued job's shows the requeue, or its next run, not an end); and
        where the controller cannot tell.

        SLURM requeues a job (``scontrol requeue``, a preemption, a node
        failure) with SIGTERM, which submitit's process ignores, so a job
        that ends inside the cluster's ``KillWait`` writes its result, and
        SLURM runs it again. Before, the driver took that file for the
        job's result: the cell it was running, failed of the SIGTERM (its
        worker processes died of it), was NaN in the run's dataset while
        the job ran the cell again, and the launch was forgotten, so a
        resume did not wait for the job. A run's process also outlives the
        result it wrote (it still exits, running the task's exit handlers),
        and a preemption in that time requeues the job as well, which then
        ran its cell again after `run()` had returned that result."""
        from submitit.slurm.slurm import SlurmJob

        from mushin._jobs import slurm_reruns, slurm_state_ended

        if not isinstance(job, SlurmJob):
            return None
        written = _runs_written(job)
        runs = [run for there, run in written if there and run is not None]
        if not runs:
            return None
        if slurm_state_ended(job.watcher.get_state(job.job_id, mode="cache")):
            return None
        clusters = getattr(job.watcher, "clusters", None)
        shown = slurm_reruns(str(job.job_id), min(runs), clusters)
        if shown is None:
            return None
        state, restarts = shown
        return state, restarts > min(runs), written

    def _watched_end(job) -> bool:
        """Whether ``job``'s accounting shows it ended, read through its
        watcher at the pace submitit's own wait reads it; False when it
        cannot tell. Unlike `_ended`, a result file does not count."""
        try:
            return bool(job.watcher.is_done(job.job_id))
        except Exception:  # noqa: BLE001 - the scheduler may not answer
            return False

    # How often a waiting driver looks at a job on its own machine (seconds).
    _LOCAL_LOOK_S = 0.05

    def _wait_until_done(job) -> None:
        """submitit's `Job.wait`, which looks once a second whatever the job,
        at a closer pace for a job on this machine (`submitit_local`): there a
        look asks the job's process, not a scheduler, and a sweep of quick
        cells spent most of its time asleep after they had ended."""
        import time

        from submitit.local.local import LocalJob

        if not isinstance(job, LocalJob):
            job.wait()
            return
        while not job.done():
            time.sleep(_LOCAL_LOOK_S)

    # How long a waiting driver watches a job's files before it asks the
    # controller about the job again (`_await_run`): at first, and at most
    # (the pause doubles each time). A run's process mostly exits within a
    # second or two of writing its result, so the first answer usually
    # shows it ended; a requeued job pends for minutes, asked about at most
    # twice a minute. And how long the run that wrote a job's result may
    # still run before the driver says why it waits: a process that does not
    # exit (a thread the task left running) keeps its job running until
    # SLURM ends it.
    _ASK_AGAIN_S, _ASK_AGAIN_MAX_S, _RUN_ON_WARN_S = 2.0, 30.0, 120.0

    def _await_run(job, jobs, seen_ended) -> bool:
        """Wait for ``job`` to end, as submitit waits (`wait`), and on while
        SLURM runs it again after the run that wrote its result, or may yet
        (`_rerun_of`): until a later run takes that result away or records
        itself, then for that run in turn; until the controller, asked
        again (after `_ASK_AGAIN_S`, the pause doubling up to
        `_ASK_AGAIN_MAX_S`), shows that run ended with no other to follow;
        or until the job's accounting shows it ended with no other run (a
        requeued job cancelled while it was pending). Then that result
        stands. A run still going `_RUN_ON_WARN_S` after its result was
        seen is warned of once. Each other job of ``jobs`` seen ended
        meanwhile is noted in ``seen_ended``, as `_await_files` notes it.
        False for a job submitit cannot wait on, left to raise in
        `_outcome`."""
        import time

        told = None
        while True:
            try:
                _wait_until_done(job)
            except Exception:  # noqa: BLE001 - `_outcome` meets it again
                return False
            rerun = _rerun_of(job)
            if rerun is None:
                return True
            state, requeued, written = rerun
            if told is None or told[1:] != (requeued, written):
                pause, since, warned = _ASK_AGAIN_S, time.monotonic(), False
                if requeued:
                    log.info(
                        f"mushin: SLURM requeued job {job.job_id} after the run "
                        f"that wrote its result (it shows the job {state}); "
                        "waiting for its next run"
                    )
                else:
                    # The usual end of a job: its process still exiting.
                    log.debug(
                        f"mushin: job {job.job_id} wrote its result while SLURM "
                        f"shows the run that wrote it {state}; waiting for that "
                        "run to end, as SLURM may yet requeue the job"
                    )
            elif not (requeued or warned) and (
                time.monotonic() - since >= _RUN_ON_WARN_S
            ):
                warned = True
                log.warning(
                    f"mushin: job {job.job_id} wrote its result "
                    f"{time.monotonic() - since:.0f} s ago, but SLURM still "
                    f"shows the run that wrote it {state}: its process has not "
                    "exited (a thread or a child process the task started may "
                    "keep it running). mushin waits for that run to end, since "
                    "SLURM could still requeue the job and run its cells again; "
                    f"`scancel {job.job_id}` ends it, and the wait, with that "
                    "result."
                )
            told = rerun
            others = {
                id(j): j for j in jobs if j is not job and id(j) not in seen_ended
            }
            asked = time.monotonic()
            while _runs_written(job) == written:
                if _watched_end(job):
                    return True
                if time.monotonic() - asked >= pause:
                    break  # ask the controller again
                time.sleep(1.0)
                for key, other in list(others.items()):
                    if _ended(other):
                        seen_ended[key] = time.monotonic()
                        del others[key]
            else:
                continue  # a run took the result away or recorded itself
            pause = min(2 * pause, _ASK_AGAIN_MAX_S)

    def _await_files(job, jobs, seen_ended) -> None:
        """Wait for ``job`` to end (`_await_run`, which waits on where SLURM
        runs it again, or may yet), then for its result files as long as
        submitit would, counted from when the driver first saw it ended, then
        have it read them at once. While it waits for the files, each other
        job of ``jobs`` seen ended is noted in ``seen_ended``, so the waits
        for several dead jobs' files run together. A waited run read each
        job's result in turn, submitit waiting for each dead one's file, so a
        sweep whose jobs were all killed sat that long per job once they had
        ended. A job submitit cannot wait on is left to raise in
        `_outcome`."""
        import time

        if not _await_run(job, jobs, seen_ended):
            return
        seen_ended.setdefault(id(job), time.monotonic())
        tasks = list(job._sub_jobs) or [job]
        missing = [t for t in tasks if not t.paths.result_pickle.exists()]
        if missing:
            deadline = seen_ended[id(job)] + _file_wait(missing)
            others = {id(j): j for j in jobs if id(j) not in seen_ended}
            while missing and time.monotonic() < deadline:
                time.sleep(0.5)
                for key, other in list(others.items()):
                    if _ended(other):
                        seen_ended[key] = time.monotonic()
                        del others[key]
                _refresh({t.paths.folder for t in missing})
                missing = [t for t in missing if not t.paths.result_pickle.exists()]
        for task in (job, *job._sub_jobs):
            task._results_timeout_s = 0

    def load_submission(launch, jobs):
        """The launcher and the Hydra state the driver sent ``launch``'s
        jobs with, from the first of their submission files that loads;
        raises, naming the files, when none does."""
        from submitit.core.utils import DelayedSubmission

        errors = []
        for job in jobs:
            path = job.paths.submitted_pickle
            try:
                submitted = DelayedSubmission.load(path)
                function, args = submitted.function, submitted.args
                if isinstance(function, _CellGroup):
                    # A job of several cells (#348), as submitted or as its
                    # `checkpoint()` requeued it: a `_CellGroup` holding the
                    # launcher, called with the list of its cells' args,
                    # each what a one-cell job is called with.
                    function, args = function.launcher, args[0][0]
                return function, args[4]
            except Exception as exc:  # noqa: BLE001 - the next may load
                errors.append(f"{path}: {exc!r}")
        raise RuntimeError(
            f"mushin.collect could not load the submission of any job of "
            f"{launch.path.name} ({'; '.join(errors[:3])}). It needs the "
            "sweep's `.submitit/` files as the jobs left them, and the task's "
            "code importable here, as in the jobs; nothing was written."
        )

    def sweep_dir(launcher, state) -> str:
        """The ``hydra.sweep.dir`` ``launcher`` was sent with, resolved as
        `_composed` resolves it for a cell, under the Hydra state it was sent
        with: a dead or settled cell's dir starts with it. Relative when
        ``run()`` was given a relative ``working_dir``. For a launch file
        from before its ``sweep_dir``, which collect pins instead
        (`pin_sweep_dir`)."""
        with _as_submitted(state):
            return str(OmegaConf.select(launcher.config, "hydra.sweep.dir"))

    def pin_sweep_dir(launcher, path: str) -> None:
        """Make ``path`` the sweep dir of ``launcher`` and of every cell it
        composes: the dir the driver resolved ``hydra.sweep.dir`` to, as
        the launch file records it (review of #414). Otherwise collect
        resolves the submitted value again, in this process: an
        interpolation (``${oc.env:SWEEP_ROOT}``) may give another dir here
        or none, and a relative one names a dir under this process's
        working directory. `_composed` builds each cell's config anew from
        the launcher's Hydra overrides (`load_sweep_config`), not from its
        config, so the ``hydra.sweep.dir`` override is replaced too, not
        only the config's node."""
        from mushin.workflows import _to_override_element

        config = launcher.config
        key = "hydra.sweep.dir"
        # The `hydra` node is read-only: Hydra's `HydraConfig.set_config`
        # made it so in the driver, and the pickle kept the flag.
        with read_write(config.hydra):
            OmegaConf.update(config, key, path, merge=False)
            # As written, as `load_sweep_config` reads them: an override
            # holding `${...}` is an interpolation to OmegaConf, which
            # iterating the list would resolve, here.
            overrides = [
                text
                for text in OmegaConf.to_container(
                    config.hydra.overrides.hydra, resolve=False
                )
                if text.partition("=")[0].strip().lstrip("+~") != key
            ]
            overrides.append(f"{key}={_to_override_element(path)}")
            config.hydra.overrides.hydra = overrides

    def load_results(jobs) -> None:
        """Load every result file the tasks of ``jobs`` wrote, and raise,
        naming the files, when one does not load. `_wait` reads a result it
        cannot load as a job that gave none, and a cell of a job of several
        tasks is then recorded failed, its metrics file and cache entry
        deleted, though the job completed. A result holds what the task
        returned or raised (an error, or a workflow's own result: a metrics
        workflow's job returns a cell's metrics as plain JSON types), so one
        whose type comes from a module only the jobs import loads there and
        not here: refused before anything is written, the
        run can still be collected where it loads. `_wait` loads each again,
        through submitit's `job.results()`, which takes none loaded
        before.

        Each cell's return in a job of several cells (`_CellGroup`) is a
        pickle of its own, loaded and refused here as a one-cell job's
        result is."""
        import pickle

        from submitit.core.utils import pickle_load

        errors = []
        for job in jobs:
            for task in list(job._sub_jobs) or [job]:
                path = task.paths.result_pickle
                if not path.exists():
                    continue  # the task died: `_wait` records its cell
                try:
                    output = pickle_load(path)
                except Exception as exc:  # noqa: BLE001 - raised below
                    errors.append(f"{path}: {exc!r}")
                    continue
                # submitit saves `("success", result)`.
                result = output[1] if isinstance(output, tuple) else None
                if not isinstance(result, _GroupReturns):
                    continue
                for num, entry in result.items():
                    if not isinstance(entry, bytes):
                        continue
                    try:
                        pickle.loads(entry)
                    except Exception as exc:  # noqa: BLE001 - raised below
                        errors.append(f"{path} (cell #{num}): {exc!r}")
        if errors:
            more = f" and {len(errors) - 3} more" if len(errors) > 3 else ""
            raise RuntimeError(
                f"mushin.collect could not load these results of the run's jobs: "
                f"{'; '.join(errors[:3])}{more}. A result holds what the task "
                "returned or raised, so collect where the task's code and the "
                "types it returns or raises import as in the jobs; nothing was "
                "written."
            )

    @contextlib.contextmanager
    def _as_submitted(state):
        """Hydra's singletons and OmegaConf's resolvers as the driver sent
        them with the jobs, as each job's own `__call__` sets them; this
        process's are restored after."""
        from omegaconf.basecontainer import BaseContainer

        saved = (Singleton._instances, BaseContainer._resolvers)
        try:
            Singleton.set_state(state)
            yield
        finally:
            Singleton._instances, BaseContainer._resolvers = saved

    def collect_launch(launcher, state, launch, jobs) -> dict:
        """The returns of ``launch``'s cells, by job number: its jobs'
        (``jobs``, from `rebuild_jobs`) from ``launcher``'s own `_wait` (a
        dead job's cell recorded as the driver would have), and the cells
        the driver settled, composed as it composed them, with what they
        returned."""
        from hydra.core.utils import JobStatus

        from mushin._resume import read_cell_status
        from mushin._sweep_io import read_recorded_metrics
        from mushin.workflows import _FailedRun, _job_dir, _SkippedRun

        returns = {}
        with _as_submitted(state):
            if launch.cells:
                # Each cell's job, as the launch gave them to `_wait`: the
                # cells of a job of several (#348) share its one object,
                # whose result `_wait` reads once and splits per cell.
                by_id = {str(job.job_id): job for job in jobs}
                params = [
                    (
                        list(cell.overrides),
                        "hydra.sweep.dir",
                        cell.num,
                        f"job_id_for_{cell.num}",
                        state,
                    )
                    for cell in launch.cells
                ]
                cells_jobs = [by_id[cell.job_id] for cell in launch.cells]
                waited = launcher._wait(cells_jobs, params)
                returns.update(zip([c.num for c in launch.cells], waited, strict=True))
            for cell in launch.settled:
                with launcher._composed(
                    cell.overrides, cell.num, f"driver_{cell.num}"
                ) as ret:
                    pass
                if cell.value == "skipped":
                    value = _SkippedRun("not sampled")
                elif cell.value == "none":
                    value = None
                else:
                    # The driver wrote it into the cell's dir from the result
                    # it reused, and no job writes that dir; only the file
                    # its record wrote is that result (`metrics_not_recorded`).
                    cell_dir = _job_dir(ret)
                    value, not_its = read_recorded_metrics(
                        cell_dir, read_cell_status(cell_dir)
                    )
                    if not_its is not None:
                        # The cell has no result: it fails, as a reload of
                        # the sweep takes it. (One whose task returned None
                        # was settled as such, and reads no file.)
                        error = RuntimeError(
                            f"mushin.collect: cell #{cell.num}: {not_its.why}"
                        )
                        if launcher.task_function.on_error == "raise":
                            ret.status, ret.return_value = JobStatus.FAILED, error
                        else:
                            ret.status = JobStatus.COMPLETED
                            ret.return_value = _FailedRun(error)
                        returns[cell.num] = ret
                        continue
                    if value is None:
                        raise RuntimeError(
                            f"mushin.collect: cell #{cell.num}'s metrics file, "
                            f"which its run reused, is gone from {cell_dir}."
                        )
                ret.status, ret.return_value = JobStatus.COMPLETED, value
                returns[cell.num] = ret
        return returns

    def _clusters(params) -> str | None:
        """The SLURM clusters a launch's jobs were sent to, as sbatch reads
        them (`--clusters`, or `SBATCH_CLUSTERS`), or None for the default
        one: `squeue` and `scontrol` see another cluster's jobs only when
        told it."""
        extra = params.get("additional_parameters") or {}
        for key in ("clusters", "cluster"):
            value = extra.get(key)
            if isinstance(value, list | tuple):
                value = ",".join(map(str, value))
            if value:
                return str(value)
        return os.environ.get("SBATCH_CLUSTERS") or None

    def _cell_depth(config) -> int:
        """How many levels below the sweep root `hydra.sweep.subdir` puts a
        cell's dir (1 for Hydra's ``${hydra.job.num}``, 2 for
        ``a_${a}/b_${b}``), counted on the subdir's text: the driver cannot
        resolve it for a job (it may read the job's own keys), and resolving
        it would run its resolvers outside a job."""
        raw = OmegaConf.to_container(config.hydra.sweep, resolve=False)["subdir"]
        return max(len(Path(str(raw)).parts), 1)

    def _task_failed(ret) -> bool:
        """Whether one task's return is a failure, as `jobs_post_process`
        judges a job's: not COMPLETED (its error is not read, which would
        raise it), or the runner's sentinel."""
        from hydra.core.utils import JobStatus

        from mushin.workflows import _FailedRun

        return getattr(ret, "status", None) != JobStatus.COMPLETED or isinstance(
            getattr(ret, "_return_value", None), _FailedRun
        )

    def _keepable(job, exc) -> bool:
        """Whether a completed record the job's cell holds can stand for the
        job's result: a job of one task (every task of a job runs mushin's
        runner in the cell's dir, and the result is the first task's) that
        gave no result, not one that pickled an error in its place."""
        from submitit.core.utils import FailedJobError

        return getattr(job, "num_tasks", 1) == 1 and not isinstance(exc, FailedJobError)

    def _ended(job) -> bool:
        """Whether submitit knows the job has ended; False when it cannot
        tell."""
        try:
            return bool(job.done())
        except Exception:  # noqa: BLE001 - the scheduler may not answer
            return False

    # submitit puts a dead job's whole error stream in its message, and a long
    # run can write megabytes there (a progress bar redrawn with `\r` is one
    # line), so mushin keeps its start and its end, where the cause usually is.
    _HEAD_CHARS, _TAIL_CHARS = 2_000, 20_000

    def _log_of(job, params) -> str:
        """The job's log; for a job of several tasks (several nodes), the
        folder of their logs, as submitit's message names the failed task."""
        paths = job.paths
        if getattr(job, "num_tasks", 1) > 1:
            return f"{paths.folder} (one per task)"
        return str(paths.stdout if params.get("stderr_to_stdout") else paths.stderr)

    def _bounded(exc, folder):
        """``exc``, or, for a submitit error whose message is longer than
        mushin keeps, a new one of the same type with the message's start and
        end. The new one has no traceback: the original's frames hold the
        whole message. The cut text may be the job's stderr or its stdout,
        so the marker names their folder."""
        from submitit.core.utils import FailedJobError, UncompletedJobError

        message = str(exc)
        if not isinstance(exc, (UncompletedJobError, FailedJobError)) or (
            len(message) <= _HEAD_CHARS + _TAIL_CHARS
        ):
            return exc
        cut = len(message) - _HEAD_CHARS - _TAIL_CHARS
        return type(exc)(
            f"{message[:_HEAD_CHARS]}\n[... {cut} characters cut by mushin; "
            f"the job's logs are in {folder} ...]\n{message[-_TAIL_CHARS:]}"
        )

    def _summary(job, exc, params, *, unstarted=False) -> str:
        """One line, shaped like the `repr` of a task's exception, for the
        manifest, the failures list and the warning; submitit's own message,
        with the job's error stream (its start and end when long), goes to
        the cell's mushin_error.txt. submitit raises a FailedJobError only
        for a job that pickled an error instead of a result (it could not
        import the task, say, or save its result); the line says so and
        leaves the error to that file, since reading it from the traceback's
        text named the wrong exception for some tracebacks. ``unstarted``:
        the line for a job whose runner never started (it wrote no record of
        its own), which the runner tells (`_DeadJob.unstarted`)."""
        from submitit.core.utils import FailedJobError

        try:
            state = job.state
        except Exception:  # noqa: BLE001 - the scheduler may not answer
            state = "unknown"
        if isinstance(exc, FailedJobError):
            what = "raised an error instead of returning"
        elif unstarted:
            what = "ended before its runner started"
        else:
            what = "gave no result"
        if unstarted and not _wrote_a_log(job):
            # A job cancelled while it was pending never ran: naming the log
            # it would have written sent the reader to a file that is not
            # there. Its folder holds only its submission.
            where = f"it wrote no log (its folder: {job.paths.folder})"
        else:
            where = f"its log: {_log_of(job, params)}"
        message = f"submitit job {job.job_id} {what} (state: {state}); {where}"
        return f"{type(exc).__name__}({message!r})"

    def _wrote_a_log(job) -> bool:
        """Whether the job's first task left a log (its stdout or stderr);
        True when that cannot be told, so the summary keeps naming it."""
        paths = job.paths
        try:
            return Path(paths.stdout).exists() or Path(paths.stderr).exists()
        except OSError:
            return True

    class _Unreturned:
        """A cell of a job of several with no return of its own (#348):
        ``why`` is ``"raised"`` (its Hydra job raised outside its task, or
        its return would not load once pickled, so it would take the whole
        job's result down with it) or ``"not run"`` (an error between two
        cells, a time limit's signal say, stopped the job before it), and
        ``text`` the traceback."""

        def __init__(self, why: str, text: str):
            self.why, self.text = why, text

    class _GroupReturns(dict):
        """What a job of several cells returns: each cell's return, its
        `JobReturn` pickled apart, or an `_Unreturned`, by its Hydra job
        number (#348). `_wait` tells it from a one-cell job's `JobReturn`
        by its type."""

    def _saved_cells(token: str) -> Path | None:
        """Where a job of several cells saves each cell it completes (#419):
        a folder of its own in the job's log folder, named for the job and
        for the submission ``token`` its `_CellGroup` was sent with, or None
        outside a submitit job.

        SLURM runs a requeued job again from the submission it last saved:
        the one it was sent with, when nothing checkpointed the job (a
        preemption without a signal first, SLURM's default, or a node
        failure). The cells it completed before are read back from here and
        skipped. The token keeps another launch's job, given the same id (a
        local job's id is its controller's pid), from skipping cells it
        never ran."""
        if not os.environ.get("SUBMITIT_EXECUTOR"):
            return None
        import submitit

        try:
            env = submitit.JobEnvironment()
            return Path(env.paths.folder) / f"{env.job_id}_cells_{token}"
        except (RuntimeError, KeyError):  # not in a submitit job after all
            return None

    def _load_saved_cell(folder: Path, num: int) -> bytes | None:
        """The return this job saved for cell ``num`` (`_save_cell`),
        pickled, or None to run the cell (again): none saved, or one that
        does not load back to a completed cell's return."""
        import pickle

        path = folder / f"{num}.pkl"
        try:
            data = path.read_bytes()
            ret = pickle.loads(data)
        except FileNotFoundError:
            return None
        except Exception:  # noqa: BLE001 - one that does not load is run again
            log.warning(f"mushin: running cell {num} again: {path} does not load")
            return None
        return None if _task_failed(ret) else data

    def _save_cell(folder: Path, num: int, data: bytes) -> None:
        """Save cell ``num``'s pickled return for a run of this job again,
        whole or not at all: written aside and synced to disk, then renamed
        over, so a node that fails while it writes leaves no part of it."""
        path = folder / f"{num}.pkl"
        aside = path.with_name(f"{path.name}.{os.getpid()}.tmp")
        try:
            folder.mkdir(parents=True, exist_ok=True)
            with open(aside, "wb") as file:
                file.write(data)
                file.flush()
                os.fsync(file.fileno())
            os.replace(aside, path)
        except OSError as exc:
            with contextlib.suppress(OSError):
                aside.unlink(missing_ok=True)
            # The cell's return is still the job's result: only a run of the
            # job again would run the cell again, as it did before.
            log.warning(
                f"mushin: could not save cell {num} in {folder} ({exc!r}): "
                "if SLURM runs this job again, it runs the cell again"
            )

    class _CellGroup:
        """The callable each job of several cells runs (#348): the cells'
        Hydra jobs, one after another, each through the launcher's own
        `__call__` (so through Hydra's `run_job`, as a one-cell job runs),
        skipping those it finished before it was run again: in ``done``,
        which a requeued job carries from its `checkpoint()`, or saved as
        each completed (`_saved_cells`), which a job SLURM runs again from
        the submission it was sent with reads back (#419). Either way it
        runs again the cell it was in, as that cell's one-cell job would.

        Only a cell that completed is saved, not one that failed: SLURM
        requeues a job without the signal submitit checkpoints at by
        sending every process of it SIGTERM, which submitit's own process
        ignores but the task's processes (a DataLoader's workers) die of,
        so the cell the job was in may fail of the requeue itself. And a
        job preempted with submitit's signal late in its time limit (past
        80% of it, or in its last ten minutes), which submitit takes for a
        timeout, fails its cell with "timed-out too many times" once
        ``max_num_timeout`` is spent, while SLURM requeues it. Saved, such a
        cell would stay failed. A cell that failed for its own reasons runs
        again too, and fails again. A checkpoint carries the cells that
        failed: it is taken at the signal, so every failure in it came
        before.

        A cell's error never stops the job: Hydra returns a task that raised
        as a FAILED return, and an error outside the task (in `run_job`, or
        a return that would not load) is the cell's `_Unreturned`, so the
        job's later cells still run and its result can still be saved, as
        the other cells' one-cell jobs would. Only an `Exception` is caught:
        submitit's requeue exits with `SystemExit`, and the local
        controller stops a job with `SIGINT`.

        ``done`` maps a finished cell's job number to ``(how, value)``: its
        return, pickled (``"returned"``), or the traceback of a cell that
        ``"raised"``. ``token`` names the submission, the same in every
        job it sent and in their checkpoints. A group mushin 0.22.3 or
        older pickled (a job queued before an upgrade) has none: it saves no
        cell, as it did not then, and its checkpoint is given one."""

        def __init__(self, launcher, done=(), token=None):
            import uuid

            self.launcher = launcher
            self.done = dict(done)
            self.token = token or uuid.uuid4().hex

        def __call__(self, cells):
            import pickle
            import traceback

            import cloudpickle

            _begin_run()
            done = dict(self.done)
            token = getattr(self, "token", None)
            saved = None if token is None else _saved_cells(token)
            if saved is not None:
                for params in cells:
                    if params[2] not in done:
                        data = _load_saved_cell(saved, params[2])
                        if data is not None:
                            done[params[2]] = ("returned", data)
                self.done = dict(done)
            try:
                for params in cells:
                    num = params[2]
                    if num in done:
                        continue  # finished before the job was run again
                    try:
                        ret = self.launcher(*params)
                        # Each cell's return is a pickle of its own, which
                        # the driver loads apart from the others: one it
                        # cannot load (a type from a module only the job
                        # imports) is that cell's error, not the whole job's,
                        # and the job's result, bytes and text, always
                        # pickles. Loaded back here too: a return that
                        # pickles but does not unpickle anywhere (an
                        # exception whose __init__ takes two arguments) is
                        # the cell's error, said in the job. Pickled now: a
                        # task that refills and returns one dict for every
                        # cell would otherwise leave each cell the last's
                        # values by the time the job returns (#412).
                        data = cloudpickle.dumps(ret)
                        pickle.loads(data)
                        done[num] = ("returned", data)
                        completed = not _task_failed(ret)
                    except Exception:  # noqa: BLE001 - the cell's, not the job's
                        done[num] = ("raised", traceback.format_exc())
                        completed = False
                    self.done = dict(done)
                    if saved is not None and completed:
                        _save_cell(saved, num, data)
            except Exception:  # noqa: BLE001 - e.g. a signal's error between cells
                # Raised outside any cell's Hydra job: the job stops here,
                # and returns what it finished.
                text = traceback.format_exc()
                for params in cells:
                    done.setdefault(params[2], ("not run", text))
            # Of classes kept the same objects across the plugin scan each
            # cell's `run_job` runs (`_keep_first_classes`): pickled by
            # reference, as classes the driver's `_wait` knows.
            return _GroupReturns(
                {
                    num: value if how == "returned" else _Unreturned(how, value)
                    for num, (how, value) in done.items()
                }
            )

        def checkpoint(self, cells):
            """The plugin's `checkpoint`, carrying the cells this job
            finished, so a requeued job skips them and runs again only the
            one it was in, as that cell's one-cell job would."""
            import submitit

            return submitit.helpers.DelayedSubmission(
                _CellGroup(self.launcher, self.done, getattr(self, "token", None)),
                cells,
            )

    class MushinSlurmLauncher(_MushinSubmititMixin, _plugin_launcher.SlurmLauncher):
        pass

    class MushinLocalLauncher(_MushinSubmititMixin, _plugin_launcher.LocalLauncher):
        pass

    # The plugin's configs, plus mushin's one field: how many cells each job
    # runs, one after another (#348). The launcher's `__init__` takes it out
    # of the params submitit sees.
    @dataclass
    class MushinSlurmQueueConf(_plugin_config.SlurmQueueConf):
        _target_: str = "hydra_plugins.mushin_submitit.launcher.MushinSlurmLauncher"
        cells_per_job: int = 1

    @dataclass
    class MushinLocalQueueConf(_plugin_config.LocalQueueConf):
        _target_: str = "hydra_plugins.mushin_submitit.launcher.MushinLocalLauncher"
        cells_per_job: int = 1

    def _keep_first_classes(namespace: dict) -> None:
        """Bind each class this module defines to the one its first
        execution made, so its classes stay the same objects (#419).

        Hydra's plugin scan executes this module again, in place, in every
        process that runs a Hydra app or job (each job's first `run_job`
        included), and each class statement binds a new class. cloudpickle
        pickles an object whose class its module no longer binds by value,
        and a job's checkpoint holds the launcher and its config, typed by a
        queue conf above: the classes a requeued job rebuilt from that pickle
        failed to pickle at its next checkpoint ("cannot pickle
        'weakref.ReferenceType' object"), so a job requeued a second time
        failed the cell it was in instead. Kept, they pickle by reference,
        and `isinstance` holds across scans. The first classes are kept in
        the namespace itself, which the scan executes the module in again."""
        first = namespace.setdefault("_FIRST_CLASSES", {})
        for name, value in list(namespace.items()):
            if isinstance(value, type) and value.__module__ == namespace["__name__"]:
                namespace[name] = first.setdefault(name, value)

    # After every class statement, and before the configs are stored, so the
    # store's nodes are of the classes kept.
    _keep_first_classes(globals())

    ConfigStore.instance().store(
        group="hydra/launcher",
        name="mushin_submitit_slurm",
        node=MushinSlurmQueueConf(),
        provider="mushin",
    )
    ConfigStore.instance().store(
        group="hydra/launcher",
        name="mushin_submitit_local",
        node=MushinLocalQueueConf(),
        provider="mushin",
    )
