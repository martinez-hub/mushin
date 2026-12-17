# Copyright 2023, MASSACHUSETTS INSTITUTE OF TECHNOLOGY
# SPDX-License-Identifier: MIT
"""Run a method x seed training sweep via MultiRunMetricsWorkflow and recover
checkpoint paths deterministically."""

from __future__ import annotations

import errno
import json
import os
import shutil
import uuid
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Union

# From the source module, not `mushin`, to avoid a circular import via
# mushin/__init__.
from mushin._console import warn_best_effort
from mushin.workflows import MultiRunMetricsWorkflow, multirun

TrainFn = Callable[[int], Union[str, "os.PathLike[str]"]]


def _method_identities(
    methods: dict[str, TrainFn],
) -> tuple[dict[str, str], list[str], dict[str, list[str]]]:
    """Each method's identity, the methods with none, and what the others'
    identities do not cover, by name.

    The identity is the one the task's resume guard takes
    (`mushin._resume.code_identity`): a function's source hash, with the
    values it closes over and the defaults its source does not write as
    literals; a functools.partial's function and bound
    arguments, through any decorator around it; a callable object's class
    source and state. A plain function's, and a partial's or an object's
    over plain values, is what this fingerprint always recorded, so a sweep
    recorded before resumes without re-training (as far as the methods
    go: see `run_training_sweep`). A method with no source is blind
    (identity "?");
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


def _is_dir(path: Path) -> bool:
    """A directory itself, not a link to one."""
    return path.is_dir() and not path.is_symlink()


def _exists(path: Path) -> bool:
    """Something is at ``path``: a file, a directory or a link, even one
    naming nothing."""
    return path.exists() or path.is_symlink()


def _clear(path: Path) -> None:
    """Remove whatever is at ``path`` (a file, a link or a directory)."""
    if _is_dir(path):
        shutil.rmtree(path)
    elif path.exists() or path.is_symlink():
        path.unlink()


def place_checkpoint(
    src: str | os.PathLike[str], dest: Path, own_dir: Path, what: str
) -> None:
    """Put the checkpoint a training function returned at ``dest``.

    A checkpoint under ``own_dir`` (the cell's own run dir, where the
    function ran) belongs to the sweep: it is moved, renamed where it can
    be and, across devices, copied and then removed from where it was. One
    anywhere else
    belongs to the caller (a pretrained baseline that a method returns for
    every seed, a file in their own models dir): it is copied and left
    where it is. Moving it deleted it there, so the next seed that returned
    the same file failed with ``FileNotFoundError``, and the caller lost it.
    A copy, not a hard link: a link would share the file's contents, so a
    function that saves each seed over one fixed path would rewrite the
    checkpoints of the seeds before it.

    The checkpoint is staged beside ``dest`` and renamed over it, so
    ``dest`` never holds a partial copy. An earlier run's checkpoint there
    that a rename cannot replace at once (a directory, or a file a
    directory replaces) is first renamed aside, beside ``dest``, and
    removed only once this one is in place. A placement that fails leaves
    the checkpoint where the function saved it, whole, and the earlier one
    at ``dest``; a process killed between the two renames leaves the
    earlier one under its hidden name, ``.<name>.<hex>.old``. ``what`` names
    the call, for the error a missing file raises.
    """
    given = Path(src)
    if not given.exists():  # through a link, to what it names
        raise FileNotFoundError(
            f"{what} returned {str(src)!r}, which does not exist: return the "
            "path of the checkpoint it saved."
        )
    # Resolved, so a link is followed to the checkpoint it names: moving a
    # relative link (Lightning's `last.ckpt`) would leave it naming nothing.
    source = given.resolve()
    if source == dest.resolve():
        return
    if dest.parent.resolve().is_relative_to(source):
        # A copy of it would hold the copy itself.
        raise ValueError(
            f"{what} returned {str(src)!r}, a directory that holds the study's "
            f"checkpoints ({str(dest.parent)!r}): return the path of the "
            "checkpoint it saved."
        )
    # The cell's own dir itself (a function that saved into "." and returned
    # it) holds the cell's status record and Hydra's snapshot: copied, never
    # moved.
    moved = source != own_dir and source.is_relative_to(own_dir)
    stage = dest.with_name(f".{dest.name}.{uuid.uuid4().hex}.tmp")
    aside = dest.with_name(f".{dest.name}.{uuid.uuid4().hex}.old")
    renamed = False  # the source itself is the stage, gone from where it was
    try:
        if moved:
            try:
                os.rename(source, stage)
                renamed = True
            except OSError as error:
                if error.errno != errno.EXDEV:
                    raise
        if not renamed:
            # A copy: the caller's checkpoint, or the run's across devices.
            # The run's is removed only once `dest` holds the whole copy
            # (below), not as `shutil.move` does, right after copying: a copy
            # that fails partway (a full disk) then leaves the source whole,
            # where restoring the stage over it put the partial copy there.
            # Links inside a moved directory stay links, as a rename keeps
            # them (Lightning's relative `last.ckpt`).
            if source.is_dir():
                shutil.copytree(source, stage, symlinks=moved)
            else:
                shutil.copy2(source, stage)
        # `os.replace` puts a file over a file at once, but cannot replace a
        # directory, nor a file with one: an earlier run's checkpoint (a
        # re-run cell's) of that kind is renamed aside first, not deleted,
        # so a replacement that fails can put it back.
        if _is_dir(dest) or (_is_dir(stage) and _exists(dest)):
            os.rename(dest, aside)
        os.replace(stage, dest)
    except BaseException:
        # Best effort: a renamed checkpoint back where the function saved
        # it (nothing is there now), and any copy cleared; the source of a
        # copy was never touched.
        try:
            if renamed and _exists(stage):
                os.rename(stage, source)
            else:
                _clear(stage)
        except OSError:
            pass
        # The earlier checkpoint back at `dest`, unless this one got there.
        try:
            if _exists(aside) and not _exists(dest):
                os.rename(aside, dest)
        except OSError:
            pass
        raise
    if _exists(aside):
        try:
            _clear(aside)
        except OSError as error:
            # As below: this checkpoint is in place, the earlier one left
            # beside it costs disk space, not the result.
            warn_best_effort(
                f"{what}'s checkpoint is at {str(dest)!r}, but the earlier one "
                f"it replaced, set aside at {str(aside)!r}, could not be "
                f"removed ({error}).",
                stacklevel=2,
            )
    if moved and not renamed:
        try:
            _clear(source)
        except OSError as error:
            # The checkpoint is in place; what is left is a second copy in
            # the run's own dir, which costs disk space, not the result. So
            # the notice never fails the cell, under `-W error` too.
            warn_best_effort(
                f"{what}'s checkpoint was copied to {str(dest)!r}, but its "
                f"original {str(source)!r} could not be removed ({error}).",
                stacklevel=2,
            )


def _fingerprint_text(names: Sequence[str], identities: dict[str, str]) -> str:
    """The text Study's methods fingerprint hashes: each name with its
    code's identity, in order.

    Joined as ``name:identity`` pairs by ``,``, as recorded sweeps were, while
    no name holds ``,`` or ``:``, so such a sweep resumes without
    re-training. A name holding either could embed another method's identity,
    so that two mappings read alike (``{"a": fa, "b": fb}`` and
    ``{"a:<fa's identity>,b": fb}``) and a resume of one reused the other's
    checkpoints: such names are written as JSON, where a name is one string
    whatever it holds."""
    texts = [str(n) for n in names]
    if any("," in t or ":" in t for t in texts):
        return json.dumps(
            [[t, identities[n]] for t, n in zip(texts, names, strict=True)]
        )
    return ",".join(f"{t}:{identities[n]}" for t, n in zip(texts, names, strict=True))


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

    Each call returns the path to a saved checkpoint; the job puts it at
    ``ckpt_dir/m{method_index}__seed{seed}.ckpt`` so paths are recoverable
    without relying on Hydra job ordering, moved if it was saved under the
    cell's own run dir and copied if elsewhere (`place_checkpoint`). Returns
    ``{method: [path_per_seed]}``.

    The sweep is run over integer method *indices* rather than the method names
    themselves: a name that Hydra would parse as another scalar (e.g. ``"1"`` or
    ``"true"``) or that contains a comma would otherwise be reinterpreted or
    split as a Hydra override. Indices are unambiguous and are mapped back to
    names here.

    ``on_error`` is forwarded to the underlying ``MultiRunMetricsWorkflow.run``.
    Under either value every cell runs: Hydra's launchers run each job to its
    end and record its error. ``"raise"`` (the default) then raises the
    first failed cell's error; ``"nan"`` records the failures. Regardless of
    ``on_error``, this function never returns checkpoints for an incomplete
    sweep: if the workflow finishes with any recorded failures
    (``wf.is_complete`` is ``False``), it raises ``IncompleteSweepError``
    instead, so ``Study.run`` can never proceed to evaluate/compare
    checkpoints from a sweep that did not fully complete.

    ``resume`` and ``capture_env`` are forwarded to the workflow's ``run`` as
    well: ``resume=True`` (requires a stable ``working_dir``) re-executes only
    the failed/missing cells of a prior sweep, and ``capture_env=True`` writes a
    full dependency snapshot alongside the per-job provenance records. Because
    cells are swept by method *index*, resume additionally fingerprints the
    methods mapping itself (each name paired with its function's source hash):
    renaming, reordering, adding/removing a method, or editing any method's
    body invalidates every completed cell (with a warning) rather than silently
    reusing checkpoints trained by different code. Coarse, but never stale.
    The methods fingerprint covers each function's own source, the values it
    closes over and the defaults its source does not write as literals; the
    project files each method's module imports are guarded
    as for any sweep, so an edited helper re-runs the sweep's cells (every
    method's: one record covers them all) with a warning naming the file.
    Installed packages and data are not covered. A sweep recorded by mushin
    0.22.1 or earlier re-trains its completed cells once on resume, with a
    warning that the task code changed: the task below closes over the
    methods and the checkpoint directory, which a task's fingerprint now
    covers and then did not.
    """
    ckpt_dir = Path(ckpt_dir).resolve()
    seeds = list(seeds)
    names = list(methods)

    # One fingerprint over (name, identity) pairs IN ORDER. Passed to the
    # task as a config value so the per-cell config fingerprint — the resume
    # guard — covers the methods mapping, which the swept (method_index, seed)
    # combo alone cannot see.
    import hashlib
    import warnings

    _identities, _blind, _uncovered = _method_identities(methods)
    # Said only on a resume: the fingerprint matters to nothing else, and a
    # plain run records it in silence.
    if _blind and resume:
        warnings.warn(
            f"resume cannot detect code changes for method(s) "
            f"{', '.join(map(repr, sorted(_blind)))}: their source is unreadable "
            "and no fallback identity applies. Re-run from a fresh working_dir "
            "after editing them.",
            UserWarning,
            stacklevel=2,
        )
    if _uncovered and resume:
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
    _fp_src = _fingerprint_text(names, _identities)
    methods_fp = hashlib.sha256(_fp_src.encode()).hexdigest()[:16]

    def task(method_index, seed, methods_fingerprint=""):
        name = names[method_index]
        # Before the call: the cell's own dir is the one Hydra ran it in
        # (run() keeps hydra.job.chdir=True), whatever the function does
        # with the current directory.
        own_dir = Path.cwd().resolve()
        src = methods[name](seed)
        what = f"train_fn for method={name!r} seed={seed}"
        if src is None:
            raise ValueError(f"{what} returned no checkpoint path")
        # Made here, not before the launch, so a sweep that run() refuses
        # leaves no empty directory behind.
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        dest = ckpt_dir / f"m{method_index}__seed{seed}.ckpt"
        place_checkpoint(src, dest, own_dir, what)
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
        where = "" if working_dir is None else f" and working_dir={str(working_dir)!r}"
        raise IncompleteSweepError(
            f"{len(failed)} run(s) failed ({', '.join(map(str, failed))}); "
            f"fix the cause and re-run with resume=True{where} to complete the "
            "sweep before comparing."
        )

    return {
        names[i]: [str(ckpt_dir / f"m{i}__seed{s}.ckpt") for s in seeds]
        for i in range(len(names))
    }
