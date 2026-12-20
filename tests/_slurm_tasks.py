# Copyright 2023, MASSACHUSETTS INSTITUTE OF TECHNOLOGY
# SPDX-License-Identifier: MIT
"""The task and the driver of the tests marked `slurm_cluster`
(tests/test_slurm_cluster.py, tests/test_slurm_node.py).

The task is at module level, so a SLURM job imports it by name: the tests put
this folder on the PYTHONPATH of the driver, whose environment sbatch passes
to its jobs. What the task does is the test's plan, a JSON object in
`PLAN_ENV` that maps a seed to one action per attempt (the last repeating),
so a resume can change what a cell does without changing its config.

The driver (``python -m _slurm_tasks SPEC``) runs one sweep of the task and
prints what ``run()`` returned or raised as one line starting with
`RESULT_PREFIX`. Each test runs it as a process of its own: the test can then
act on its jobs while it waits (``scancel``, ``scontrol requeue``), kill it,
or run a second driver beside it, and Hydra's process-global state stays out
of the test's process.
"""

import json
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import mushin

PLAN_ENV = "MUSHIN_SLURM_PLAN"
RESULT_PREFIX = "SLURM-TEST-RESULT "
# What the task prints of its `mushin_resume` on each rank, as JSON.
CONTEXT_PREFIX = "SLURM-TEST-CONTEXT "
# Set (to anything) to register the `settings` resolver, in the driver and
# its jobs alone: the test process registering it would change OmegaConf's
# global table, which the leak guard checks.
RESOLVER_ENV = "MUSHIN_SLURM_RESOLVER"


class Settings:
    """An object a config value holds, which no fingerprint can read (#563)."""


def _settings():
    """A container holding a `Settings`: a resolver that returns the bare
    object fails each cell before its task runs (OmegaConf's
    UnsupportedValueType), since a cell's config is resolved in place."""
    from omegaconf import OmegaConf

    return OmegaConf.create({"s": Settings()}, flags={"allow_objects": True})


# Registered on import, which a job does when it unpickles a task from here,
# and only where the variable is set. Replaced, not added: the driver runs
# this module as `__main__`, then imports it by name.
if os.environ.get(RESOLVER_ENV):
    from omegaconf import OmegaConf

    OmegaConf.register_new_resolver("settings", _settings, replace=True)


def _hog(mb: int) -> bytearray:
    """``mb`` megabytes, each page touched, so they count in the job's RSS."""
    block = bytearray(mb * 1024 * 1024)
    for i in range(0, len(block), 4096):
        block[i] = 1
    return block


@mushin.sweep
def act(seed: int, note=None, mushin_resume=None):
    """Do what the plan says for this seed on this attempt, then return the
    seed and the attempt. ``note`` is a config value the task ignores, for a
    test to change or to give an interpolation. Each rank prints its
    `mushin_resume` first (`CONTEXT_PREFIX`). The actions:

    - ``return``: return at once (also a seed the plan does not name).
    - ``raise``: raise a RuntimeError.
    - ``sleep``: sleep ten minutes, for the test or SLURM to end the job
      (each rank of a job of several tasks does what its cell's plan says).
    - ``sleep:N``: sleep N seconds, then return.
    - ``hog``: take 1500 MB and hold it, past a 1 GB ``--mem``.
    - ``linger:N``: return, then stay in the process N seconds after
      submitit has written the result (an ``atexit`` handler), as a slow
      interpreter exit does: the job is still running with its result
      written.
    - ``rank``: return the rank (``SLURM_PROCID``) as the value.
    - ``exit1:N``: rank 1 sleeps N seconds and exits with status 9, without
      Python's cleanup; rank 0 returns at once.
    - ``child:N``: run ``sleep N`` as a child process, which fails the
      cell if the child is killed.
    - ``ckpt:N``: write ``last.ckpt`` in the cell's dir (naming the attempt
      and the checkpoint it was handed), then sleep N seconds.
    """
    plan = json.loads(os.environ.get(PLAN_ENV) or "{}")
    actions = plan.get(str(seed)) or ["return"]
    attempt = mushin_resume.attempt
    rank = int(os.environ.get("SLURM_PROCID", "0"))
    action, _, arg = actions[min(attempt, len(actions)) - 1].partition(":")
    print(f"seed {seed} attempt {attempt}: {action} {arg}".rstrip(), flush=True)
    context = {
        "rank": rank,
        "attempt": attempt,
        "is_resume": mushin_resume.is_resume,
        "last_ckpt": None
        if mushin_resume.last_ckpt is None
        else str(mushin_resume.last_ckpt),
    }
    print(CONTEXT_PREFIX + json.dumps(context), flush=True)
    if action == "rank":
        return {"value": float(rank), "attempt": float(attempt)}
    if action == "raise":
        raise RuntimeError(f"seed {seed} fails on purpose")
    if action == "sleep":
        time.sleep(float(arg or 600))
    elif action == "hog":
        _kept = _hog(1500)
        time.sleep(60)
    elif action == "linger":
        import atexit

        atexit.register(time.sleep, float(arg))
    elif action == "exit1":
        if rank == 1:
            time.sleep(float(arg))
            os._exit(9)
    elif action == "child":
        subprocess.run(["sleep", arg], check=True)
    elif action == "ckpt":
        (Path(mushin_resume.dir) / "last.ckpt").write_text(json.dumps(context))
        time.sleep(float(arg))
    elif action != "return":
        raise ValueError(f"unknown action {action!r} in the plan")
    return {"value": float(seed), "attempt": float(attempt)}


def main(spec: dict) -> None:
    """Run ``act`` over ``spec["seeds"]`` into ``spec["working_dir"]`` on
    ``submitit_slurm``, with ``mushin.slurm(**spec["slurm"])`` (or, with
    ``spec["raw"]``, ``spec["slurm"]`` itself) and ``run(**spec["run"])``,
    and print the outcome as JSON."""
    started = time.monotonic()
    try:
        ds = act.run(
            seed=mushin.multirun(spec["seeds"]),
            working_dir=spec["working_dir"],
            launcher="submitit_slurm",
            # A job of several tasks, which `mushin.slurm` refuses (it is for
            # jobs of one task), is configured with a plain mapping.
            launcher_config=(
                spec["slurm"] if spec.get("raw") else mushin.slurm(**spec["slurm"])
            ),
            **spec.get("run", {}),
        )
    except Exception as exc:  # noqa: BLE001 - reported to the test, which judges it
        outcome = {"raised": f"{type(exc).__name__}: {exc}"}
    else:
        if isinstance(ds, dict):  # run(wait=False): what it submitted
            outcome = {"values": None, "submitted": ds}
        else:
            outcome = {"values": {k: ds[k].values.tolist() for k in ds.data_vars}}
        if spec.get("paths"):
            outcome["paths"] = _paths(spec["working_dir"])
    outcome["elapsed"] = round(time.monotonic() - started, 1)
    print(RESULT_PREFIX + json.dumps(outcome, default=str), flush=True)


def _paths(working_dir) -> dict:
    """How the run just made, and a reload of ``working_dir``, name the
    sweep's dir and each cell's (T20)."""
    wf = act.workflow
    subdirs = "include_working_subdirs_as_data_var"
    reloaded = act.workflow_cls().load_from_dir(working_dir, "mushin_metrics.json")
    return {
        "working_dir": str(wf.working_dir),
        "failures": [str(failure["working_dir"]) for failure in wf.failures],
        "subdirs": wf.to_xarray(**{subdirs: True})["working_subdir"].values.tolist(),
        "reloaded_working_dir": str(reloaded.working_dir),
        "reloaded": reloaded.to_xarray(**{subdirs: True})[
            "working_subdir"
        ].values.tolist(),
    }


# What the tests act through. -------------------------------------------------

TESTS = Path(__file__).resolve().parent


class Driver:
    """A driver process: one `main` run, its output in a log file (a pipe
    left unread could fill and stall it)."""

    def __init__(
        self,
        working_dir,
        seeds,
        *,
        plan=None,
        slurm=None,
        raw=False,
        env=None,
        python=sys.executable,
        paths=False,
        **run,
    ):
        """``raw`` gives ``slurm`` as the launcher config itself; ``env`` adds
        to the driver's environment, which its jobs inherit (its
        ``PYTHONPATH`` replaces the test's, after this folder); ``python``
        runs it; ``paths`` reports `_paths`."""
        working_dir = Path(working_dir)
        working_dir.parent.mkdir(parents=True, exist_ok=True)
        spec = {
            "working_dir": str(working_dir),
            "seeds": list(seeds),
            "slurm": {"timeout_min": 10, "partition": "main", **(slurm or {})},
            "run": run,
            "raw": raw,
            "paths": paths,
        }
        env = {**os.environ, **(env or {})}
        env[PLAN_ENV] = json.dumps({str(k): v for k, v in (plan or {}).items()})
        path = [str(TESTS), env.get("PYTHONPATH", "")]
        env["PYTHONPATH"] = os.pathsep.join(p for p in path if p)
        fd, log = tempfile.mkstemp(
            prefix="driver-", suffix=".log", dir=working_dir.parent
        )
        self.log = Path(log)
        with os.fdopen(fd, "w") as out:
            self.process = subprocess.Popen(
                [python, "-m", "_slurm_tasks", json.dumps(spec)],
                cwd=working_dir.parent,
                env=env,
                stdout=out,
                stderr=subprocess.STDOUT,
            )

    def outcome(self, timeout: float = 600) -> dict:
        """What the run returned (``values``: each data variable's values,
        None for a run that did not wait) or raised (``raised``)."""
        try:
            self.process.wait(timeout)
        except subprocess.TimeoutExpired:
            self.kill()
            raise AssertionError(
                f"the driver did not return in {timeout:g} s:\n{self.output()}"
            ) from None
        text = self.log.read_text()
        results = [ln for ln in text.splitlines() if ln.startswith(RESULT_PREFIX)]
        assert results, f"the driver printed no result:\n{self.output()}"
        return json.loads(results[-1][len(RESULT_PREFIX) :])

    def output(self) -> str:
        return self.log.read_text()[-8000:]

    def kill(self) -> None:
        if self.process.poll() is None:
            self.process.kill()
            self.process.wait()


def until(what: str, check, timeout: float = 240):
    """``check()``'s first true value, asked every half second."""
    deadline = time.monotonic() + timeout
    while True:
        value = check()
        if value:
            return value
        if time.monotonic() > deadline:
            raise AssertionError(f"waited {timeout:g} s for {what}")
        time.sleep(0.5)


def record(working_dir, cell: int) -> dict:
    """The cell's record, {} before it has one."""
    from mushin._resume import STATUS_FILE

    try:
        return json.loads((Path(working_dir) / str(cell) / STATUS_FILE).read_text())
    except FileNotFoundError:
        return {}


def error(working_dir, cell: int) -> str:
    """What the cell's error file says."""
    from mushin._sweep_io import ERROR_FILE

    return (Path(working_dir) / str(cell) / ERROR_FILE).read_text()


def running(working_dir, cell: int, timeout: float = 240) -> str:
    """The id of the cell's job, once the cell runs."""

    def job():
        rec = record(working_dir, cell)
        return rec.get("status") == "running" and rec["submitit"]["job_id"]

    return until(f"cell {cell} to run", job, timeout)


def completed(working_dir, cell: int, timeout: float = 240) -> dict:
    """The cell's record, once it says the cell completed."""

    def done():
        rec = record(working_dir, cell)
        return rec if rec.get("status") == "completed" else None

    return until(f"cell {cell} to complete", done, timeout)


def job_info(job: str) -> dict:
    """``scontrol show job``'s fields of the job, {} once SLURM forgets it."""
    shown = subprocess.run(
        ["scontrol", "--oneliner", "show", "job", job],
        capture_output=True,
        text=True,
        check=False,
    )
    if shown.returncode:
        return {}
    return dict(re.findall(r"(\w+)=(\S*)", shown.stdout.splitlines()[0]))


def sacct_states(job: str) -> list[str]:
    """The state sacct gives each run of the job (a requeued job has one
    row per run), oldest first."""
    out = subprocess.run(
        ["sacct", "--noheader", "--parsable2", "-X", "-D", "-j", job, "-o", "State"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    return out.split()


def cancel_jobs_under(folder) -> None:
    """Cancel every job submitted from under ``folder`` (what a failed
    test left queued or running)."""
    listed = subprocess.run(
        # The array's own id: a queued array's tasks show as one line,
        # `12_[3-5%1]`, which scancel does not take.
        ["squeue", "--noheader", "-o", "%F|%Z"],
        capture_output=True,
        text=True,
        check=False,
    ).stdout
    root = str(Path(folder).resolve())
    jobs = sorted(
        {
            job
            for job, _, workdir in (ln.partition("|") for ln in listed.splitlines())
            if workdir == root or workdir.startswith(root + os.sep)
        }
    )
    if jobs:
        subprocess.run(["scancel", *jobs], check=False)


if __name__ == "__main__":
    # Through the module's own name: run as `__main__`, `act` would be
    # pickled as `__main__.act`, which a job cannot import.
    import _slurm_tasks

    _slurm_tasks.main(json.loads(sys.argv[1]))
