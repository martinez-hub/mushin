# Copyright 2023, MASSACHUSETTS INSTITUTE OF TECHNOLOGY
# SPDX-License-Identifier: MIT
"""Run a method x seed training sweep via MultiRunMetricsWorkflow and recover
checkpoint paths deterministically."""

from __future__ import annotations

import os
import shutil
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Union

# From the source module, not `mushin`, to avoid a circular import via
# mushin/__init__.
from mushin.workflows import MultiRunMetricsWorkflow, multirun

TrainFn = Callable[[int], Union[str, "os.PathLike[str]"]]


def _method_identities(
    methods: dict[str, TrainFn],
) -> tuple[dict[str, str], list[str], dict[str, list[str]]]:
    """Each method's identity, the methods with none, and what the others'
    identities do not cover, by name.

    The identity is the one the task's resume guard takes
    (`mushin._resume.code_identity`): a function's source hash; a
    functools.partial's function and bound arguments, through any decorator
    around it; a callable object's class source and state. A plain
    function's, and a partial's or an object's over plain values, is what
    this fingerprint always recorded, so a sweep recorded before resumes
    without re-training. A method with no source is blind (identity "?");
    one whose identity leaves a bound value out names it. Both are decided
    by what `code_identity` reports, never by the identity's text, which
    holds the bound values' own (a URL's "?", say)."""
    from mushin._resume import code_identity

    identities: dict[str, str] = {}
    blind: list[str] = []
    uncovered: dict[str, list[str]] = {}
    for name, fn in methods.items():
        identity, missed = code_identity(fn)
        identities[name] = "?" if identity is None else identity
        if identity is None:
            blind.append(name)
        elif missed:
            uncovered[name] = missed
    return identities, blind, uncovered


def run_training_sweep(
    methods: dict[str, TrainFn],
    seeds: Sequence[int],
    ckpt_dir: str | os.PathLike[str],
    working_dir: str | None = None,
    on_error: str = "raise",
    resume: bool = False,
    capture_env: bool = False,
) -> dict[str, list[str]]:
    """Run ``methods[name](seed)`` for every (name, seed) via a Hydra sweep.

    Each call returns the path to a saved checkpoint; the job relocates it to
    ``ckpt_dir/m{method_index}__seed{seed}.ckpt`` so paths are recoverable
    without relying on Hydra job ordering. Returns ``{method: [path_per_seed]}``.

    The sweep is run over integer method *indices* rather than the method names
    themselves: a name that Hydra would parse as another scalar (e.g. ``"1"`` or
    ``"true"``) or that contains a comma would otherwise be reinterpreted or
    split as a Hydra override. Indices are unambiguous and are mapped back to
    names here.

    ``on_error`` is forwarded to the underlying ``MultiRunMetricsWorkflow.run``
    (``"raise"`` is the default and aborts on the first failure; ``"nan"`` is
    fail-soft: it keeps going and records failures). Regardless of ``on_error``, this function never
    returns checkpoints for an incomplete sweep: if the workflow finishes with
    any recorded failures (``wf.is_complete`` is ``False``), it raises
    ``IncompleteSweepError`` instead, so ``Study.run`` can never proceed to
    evaluate/compare checkpoints from a sweep that did not fully complete.

    ``resume`` and ``capture_env`` are forwarded to the workflow's ``run`` as
    well: ``resume=True`` (requires a stable ``working_dir``) re-executes only
    the failed/missing cells of a prior sweep, and ``capture_env=True`` writes a
    full dependency snapshot alongside the per-job provenance records. Because
    cells are swept by method *index*, resume additionally fingerprints the
    methods mapping itself (each name paired with its function's source hash):
    renaming, reordering, adding/removing a method, or editing any method's
    body invalidates every completed cell (with a warning) rather than silently
    reusing checkpoints trained by different code. Coarse, but never stale.
    The methods fingerprint covers each function's own source, not values it
    closes over; the project files each method's module imports are guarded
    as for any sweep, so an edited helper re-runs the sweep's cells (every
    method's: one record covers them all) with a warning naming the file.
    Installed packages and data are not covered.
    """
    ckpt_dir = Path(ckpt_dir).resolve()
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    seeds = list(seeds)
    names = list(methods)

    # One fingerprint over (name, identity) pairs IN ORDER. Passed to the
    # task as a config value so the per-cell config fingerprint — the resume
    # guard — covers the methods mapping, which the swept (method_index, seed)
    # combo alone cannot see.
    import hashlib
    import warnings

    _identities, _blind, _uncovered = _method_identities(methods)
    if _blind:
        warnings.warn(
            f"resume cannot detect code changes for method(s) "
            f"{', '.join(map(repr, sorted(_blind)))}: their source is unreadable "
            "and no fallback identity applies. Re-run from a fresh working_dir "
            "after editing them.",
            UserWarning,
            stacklevel=2,
        )
    if _uncovered:
        parts = "; ".join(
            f"{n!r}: {', '.join(what)}" for n, what in sorted(_uncovered.items())
        )
        warnings.warn(
            f"resume cannot detect every change to method(s) {parts}, which "
            "their fingerprint does not cover: a resume reuses their "
            "checkpoints across such a change. Re-run from a fresh working_dir "
            "after changing it.",
            UserWarning,
            stacklevel=2,
        )
    _fp_src = ",".join(f"{n}:{_identities[n]}" for n in names)
    methods_fp = hashlib.sha256(_fp_src.encode()).hexdigest()[:16]

    def task(method_index, seed, methods_fingerprint=""):
        name = names[method_index]
        src = methods[name](seed)
        if src is None:
            raise ValueError(
                f"train_fn for method={name!r} seed={seed} returned no checkpoint path"
            )
        dest = ckpt_dir / f"m{method_index}__seed{seed}.ckpt"
        shutil.move(str(src), str(dest))
        return {"checkpoint": str(dest)}

    sweep_cls = type(
        "_StudySweep",
        (MultiRunMetricsWorkflow,),
        {
            "task": staticmethod(task),
            # The task lives in mushin; the project code to guard is what the
            # training functions' modules import. Recorded per cell like any
            # sweep's, so an edited helper re-runs the cells and a Study sweep
            # recorded before this guard resumes without re-training.
            "_mushin_code_roots": tuple(methods[n] for n in names),
        },
    )
    wf = sweep_cls()
    wf.run(
        method_index=multirun(list(range(len(names)))),
        seed=multirun(seeds),
        methods_fingerprint=methods_fp,
        working_dir=working_dir,
        on_error=on_error,
        resume=resume,
        capture_env=capture_env,
    )

    if not wf.is_complete:
        # local import: keep `import mushin` from pulling in the benchmark
        # subsystem (see mushin/study/_load.py for the same pattern).
        from mushin.benchmark import IncompleteSweepError

        failed = [f["combo"] for f in wf.failures]
        raise IncompleteSweepError(
            f"{len(failed)} run(s) failed ({', '.join(map(str, failed))}); "
            "fix the cause and re-run with resume=True to complete the sweep "
            "before comparing."
        )

    return {
        names[i]: [str(ckpt_dir / f"m{i}__seed{s}.ckpt") for s in seeds]
        for i in range(len(names))
    }
