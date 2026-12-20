# Copyright 2023, MASSACHUSETTS INSTITUTE OF TECHNOLOGY
# SPDX-License-Identifier: MIT
"""`mushin.slurm`: the resources of a sweep's SLURM jobs (#346).

Standard library only: `import mushin` loads this module, and the check below
runs only when the helper is called.
"""

from __future__ import annotations

import math
import numbers
import os
import re
import shutil
import subprocess
import time
import warnings
from typing import Any

#: How long the check waits for `scontrol` before leaving the request unjudged.
_SCONTROL_TIMEOUT_S = 10

#: `additional_parameters` options (written into the job script with the
#: helper's) that send the job where the check does not look.
_ELSEWHERE = ("partition", "time", "qos", "clusters", "cluster")

#: sbatch reads these from its environment over the job script's #SBATCH
#: lines, so they decide where and how long a job runs (sbatch's INPUT
#: ENVIRONMENT VARIABLES). Its other SBATCH_* variables are not looked at.
_ENV = {
    "partition": "SBATCH_PARTITION",
    "account": "SBATCH_ACCOUNT",
    "qos": "SBATCH_QOS",
    "time": "SBATCH_TIMELIMIT",
}

#: How long an answer from `scontrol` (or its absence) is kept.
_ANSWER_TTL_S = 300


def slurm(
    *,
    gpus: int = 0,
    cpus: int | None = None,
    mem_gb: int | None = None,
    timeout_min: int | None = None,
    partition: str | None = None,
    account: str | None = None,
    qos: str | None = None,
    setup: list[str] | None = None,
    cells_per_job: int = 1,
    check: bool = True,
    **extra: Any,
) -> dict[str, Any]:
    """The ``launcher_config`` of a sweep that runs its cells as SLURM jobs of
    one task.

    Pass it with ``launcher="submitit_slurm"`` (the ``slurm`` extra)::

        experiment.run(
            lr=mushin.multirun([0.01, 0.1]),
            launcher="submitit_slurm",
            launcher_config=mushin.slurm(gpus=1, timeout_min=120, partition="gpu"),
        )

    Each job runs one task, with ``gpus`` GPUs and ``cpus`` CPUs, so a cell
    runs once (a job of several tasks runs the cell once per task). A cell
    that trains with DDP, on one node or several, runs a task per GPU: build
    its config with ``mushin.submitit_slurm_config`` instead. Each job runs
    one cell, or ``cells_per_job`` of them, for a sweep of many short cells.

    Parameters
    ----------
    gpus : int
        GPUs per job (``--gpus-per-node``); 0, the default, requests none.
    cpus : int, optional
        CPUs for the job's task (``--cpus-per-task``); unset leaves SLURM's
        default (which can depend on the GPUs asked for).
    mem_gb : int, optional
        Memory per job, in whole GB (``--mem``); unset leaves SLURM's default.
    timeout_min : int, optional
        The job's time limit, in minutes (``--time``); 60 when unset, as in
        hydra-submitit-launcher. It must leave room for submitit's timeout
        signal, which SLURM sends ``signal_delay_s`` (120 by default, one of
        ``**extra``) before the limit: ``run()`` refuses a limit the delay
        does not fit in (``timeout_min`` of 1 or 2 by default), whose jobs
        would be signalled as they start.
    partition, account, qos : str, optional
        Written into each job's script; unset leaves SLURM's defaults. An
        ``SBATCH_PARTITION``, ``SBATCH_ACCOUNT``, ``SBATCH_QOS`` or
        ``SBATCH_TIMELIMIT`` in the environment that submits the jobs
        overrides the script (sbatch reads them first); one that overrides an
        argument given here warns.
    setup : list of str, optional
        Shell lines each job runs before the cell, such as ``module load
        cuda`` or ``export OMP_NUM_THREADS=8``, run as written. They cannot
        choose the Python: each job runs the driver's own interpreter, by its
        path. A shell variable is written ``$HOME``, not ``${HOME}``: Hydra
        reads every ``${...}`` as its own interpolation, so no line may hold
        one.
    cells_per_job : int
        The cells each job runs, one after another, in one Python process;
        1, the default, gives each cell a job of its own. The cells a sweep
        submits are grouped in order, so a job runs up to this many. ``timeout_min``
        is the job's, for all of them, and ``array_parallelism`` counts jobs,
        not cells. What a cell leaves in the process (module state, GPU
        memory it still references) is there for the next.
    check : bool
        Check the request against the cluster when this is called: see below.
    **extra
        Other fields of hydra-submitit-launcher's SLURM config, passed through
        unchecked (``array_parallelism``, ``constraint``, ``gres``,
        ``additional_parameters``, ...), except one the helper has already
        written (``nodes``, ``tasks_per_node``, and the field of each argument
        given). What they ask of SLURM, including more tasks, is yours.

    Returns
    -------
    dict
        The launcher config; nothing is submitted.

    Notes
    -----
    With ``check=True``, on a machine with ``scontrol`` (where ``run()`` will
    submit from), it refuses a request SLURM would reject or never start, as
    ``scontrol`` states it: a partition that does not exist, or a time limit
    past the partition's ``MaxTime``. It names the partitions whose time limit
    fits, and never picks one for you. It judges only a partition named here
    or in ``SBATCH_PARTITION`` (a job that names none can be routed by the
    cluster), and no time limit under a QoS, which can lift it (one that the
    account's default QoS lifts is not seen: pass ``check=False``). GPUs and
    accounts are not judged: ``scontrol`` lists a partition's GPUs only where
    the cluster accounts for them, and an account may run in a partition
    through its parent account. Nothing is judged when ``scontrol`` is
    missing, slow or unreadable, when ``additional_parameters`` sets the
    partition, time, QoS or cluster (or ``SBATCH_CLUSTERS`` is set), or
    inside a job. The answer is kept for five minutes.
    """
    gpus = _whole("gpus", gpus, 0)
    cells_per_job = _whole("cells_per_job", cells_per_job, 1)
    timeout_min_given = timeout_min is not None
    timeout_min = _whole("timeout_min", 60 if timeout_min is None else timeout_min, 1)
    config: dict[str, Any] = {
        "nodes": 1,
        "tasks_per_node": 1,
        "timeout_min": timeout_min,
    }
    if cpus is not None:
        config["cpus_per_task"] = _whole("cpus", cpus, 1)
    if gpus > 0:
        config["gpus_per_node"] = gpus
    if mem_gb is not None:
        # Whole GB, at least one: `--mem=0` asks SLURM for a whole node's.
        config["mem_gb"] = _whole("mem_gb", mem_gb, 1)
    named = {"partition": partition, "account": account, "qos": qos}
    for key, value in named.items():
        if value is not None:
            if not isinstance(value, str) or not value:
                raise ValueError(f"{key} must be a non-empty string, got {value!r}")
            config[key] = value
    if setup is not None:
        config["setup"] = _setup_lines(setup)
    if cells_per_job > 1:
        # Only when asked for: the config of one cell per job stays the
        # plugin's own fields (#348).
        config["cells_per_job"] = cells_per_job
    clash = sorted(config.keys() & extra.keys())
    if clash:
        raise ValueError(
            f"mushin.slurm already writes {clash!r} (a job of one task, and the "
            "field of each argument given); pass them as its arguments. For DDP, "
            "a task per GPU, use mushin.submitit_slurm_config."
        )
    config.update(extra)
    if os.environ.get("SUBMITIT_EXECUTOR"):
        # Inside a job: a module that builds its config at import is imported
        # by every job, which must neither query the controller nor warn.
        return config
    environ = {key: os.environ.get(name) for key, name in _ENV.items()}
    env_minutes = _requested_minutes(environ["time"])
    overridden = [
        (key, value)
        for key, value in named.items()
        if value is not None and environ[key] and environ[key] != value
    ]
    if timeout_min_given and environ["time"] and env_minutes != timeout_min:
        overridden.append(("timeout_min", timeout_min))
    for key, value in overridden:
        name = _ENV["time" if key == "timeout_min" else key]
        warnings.warn(
            f"{name}={os.environ[name]!r} in this environment overrides "
            f"{key}={value!r}: sbatch reads its environment over the job script.",
            UserWarning,
            stacklevel=2,
        )
    sbatch_options = {
        str(key).replace("-", "_") for key in extra.get("additional_parameters") or {}
    }
    elsewhere = sbatch_options & set(_ELSEWHERE) or os.environ.get("SBATCH_CLUSTERS")
    if check and not elsewhere:
        _check(
            environ["partition"] or partition,
            env_minutes if environ["time"] else timeout_min,
            environ["qos"] or qos,
            source=_ENV["partition"] if environ["partition"] else None,
        )
    return config


def _requested_minutes(text: str | None) -> float | None:
    """A time limit as sbatch reads one (`--time`): 0 asks for none."""
    if not text:
        return None
    minutes = _minutes(text)
    return math.inf if minutes == 0 else minutes


def _whole(name: str, value: Any, least: int) -> int:
    """``value`` as an int of at least ``least``: an integer (NumPy's too) or
    a whole float; a fraction or an infinity is refused, not truncated."""
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a whole number, got {value!r}")
    if isinstance(value, numbers.Integral):
        whole = int(value)
    elif (
        isinstance(value, numbers.Real) and math.isfinite(value) and value == int(value)
    ):
        whole = int(value)
    else:
        raise ValueError(f"{name} must be a whole number, got {value!r}")
    if whole < least:
        raise ValueError(f"{name} must be a whole number >= {least}, got {value!r}")
    return whole


def _setup_lines(setup: Any) -> list[str]:
    if not isinstance(setup, (list, tuple)) or not all(
        isinstance(line, str) for line in setup
    ):
        raise ValueError(f"setup must be a list of shell lines, got {setup!r}")
    braced = [line for line in setup if "${" in line]
    if braced:
        # run() writes launcher_config as Hydra overrides: OmegaConf reads
        # `${...}` as its own interpolation, and the override writer changes
        # backslashes and quotes in a line holding one (`_quoted`).
        raise ValueError(
            f"setup lines {braced!r} hold ${{...}}, which Hydra would read as its "
            'own interpolation: write a shell variable as $VAR (or "$VAR"suffix).'
        )
    return list(setup)


def _check(
    partition: str | None,
    minutes: float | None,
    qos: str | None,
    *,
    source: str | None = None,
) -> None:
    """Refuse a partition SLURM does not have, or a time limit past its
    MaxTime, as `scontrol` states them; judge nothing it does not state.
    ``source`` names the environment variable the partition came from."""
    if partition is None or "," in partition:
        return  # none (the cluster may route it), or several for SLURM to pick
    partitions = _partitions()
    if partitions is None:
        return
    names = {p["PartitionName"]: p for p in partitions}
    if partition not in names:
        origin = f" (from {source})" if source else ""
        raise ValueError(
            f"SLURM has no partition {partition!r}{origin}. "
            f"{_fitting(partitions, minutes)}{_SKIP}"
        )
    target = names[partition]
    limit = _minutes(target.get("MaxTime", ""))
    if qos is None and limit is not None and minutes is not None and minutes > limit:
        raise ValueError(
            f"A time limit of {minutes:g} minutes is past the limit of partition "
            f"{partition!r} (MaxTime={target['MaxTime']}). "
            f"{_fitting(partitions, minutes)}{_SKIP}"
        )


_SKIP = "Pass check=False to submit without this check."


def _fitting(partitions: list[dict[str, str]], minutes: float | None) -> str:
    if minutes is None:
        return ""
    fit = [
        p["PartitionName"]
        for p in partitions
        if (limit := _minutes(p.get("MaxTime", ""))) is not None and minutes <= limit
    ]
    if not fit:
        return f"No partition here allows {minutes:g} minutes. "
    return f"Partitions whose time limit allows {minutes:g} minutes: {', '.join(fit)}. "


#: `scontrol`'s last answer (None for none) and when it was asked.
_ANSWER: tuple[float, list[dict[str, str]] | None] | None = None


def _partitions() -> list[dict[str, str]] | None:
    """Every partition `scontrol` reports, hidden ones too, as its fields; None
    when there is no `scontrol`, it fails, it takes too long, or it reports
    nothing readable. Kept for `_ANSWER_TTL_S`, so a script that builds many
    configs asks (or waits on a slow controller) once."""
    global _ANSWER
    now = time.monotonic()
    if _ANSWER is not None and now - _ANSWER[0] < _ANSWER_TTL_S:
        return _ANSWER[1]
    _ANSWER = (now, _ask_scontrol())
    return _ANSWER[1]


def _ask_scontrol() -> list[dict[str, str]] | None:
    exe = shutil.which("scontrol")
    if exe is None:
        return None
    try:
        out = subprocess.run(
            [exe, "--all", "--oneliner", "show", "partition"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=_SCONTROL_TIMEOUT_S,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if out.returncode != 0:
        return None
    return _parse_partitions(out.stdout)


def max_array_size() -> int | None:
    """The cluster's ``MaxArraySize`` (`scontrol show config`): a job array
    holds at most that many tasks, numbered from 0, and 0 takes no array.
    None when there is no `scontrol`, it fails, it takes too long, or its
    answer does not hold the value. Asked anew each time: a launcher asks
    once per launch, before it sends an array."""
    exe = shutil.which("scontrol")
    if exe is None:
        return None
    try:
        out = subprocess.run(
            [exe, "show", "config"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=_SCONTROL_TIMEOUT_S,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if out.returncode != 0:
        return None
    return _parse_max_array_size(out.stdout)


def _parse_max_array_size(text: str) -> int | None:
    """``MaxArraySize`` from `scontrol show config` output, whose lines read
    ``Name = value`` (the name padded with spaces)."""
    found = re.search(r"^\s*MaxArraySize\s*=\s*(\d+)\s*$", text, re.MULTILINE)
    return int(found.group(1)) if found else None


def _parse_partitions(text: str) -> list[dict[str, str]] | None:
    """`scontrol --oneliner show partition` output: a record per line, of
    space-separated ``Key=value`` fields."""
    partitions = []
    for line in text.splitlines():
        fields = dict(tok.split("=", 1) for tok in line.split() if "=" in tok)
        if fields.get("PartitionName"):
            partitions.append(fields)
    return partitions or None


#: SLURM's time formats: minutes, minutes:seconds, hours:minutes:seconds,
#: days-hours, days-hours:minutes, days-hours:minutes:seconds.
_DAYS = re.compile(r"(\d+)-(\d+)(?::(\d+))?(?::(\d+))?")
_CLOCK = re.compile(r"(\d+)(?::(\d+))?(?::(\d+))?")


def _minutes(text: str) -> float | None:
    """A SLURM time limit in minutes (``inf`` for UNLIMITED), or None when
    it is not one of SLURM's formats."""
    if text.upper() in ("UNLIMITED", "INFINITE"):
        return math.inf
    if m := _DAYS.fullmatch(text):
        days, hours, minutes, seconds = (int(g or 0) for g in m.groups())
        return days * 1440 + hours * 60 + minutes + seconds / 60
    if m := _CLOCK.fullmatch(text):
        parts = [int(g) for g in m.groups() if g is not None]
        if len(parts) == 1:
            return float(parts[0])
        if len(parts) == 2:
            return parts[0] + parts[1] / 60
        hours, minutes, seconds = parts
        return hours * 60 + minutes + seconds / 60
    return None
