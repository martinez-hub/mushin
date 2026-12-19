# Copyright 2023, MASSACHUSETTS INSTITUTE OF TECHNOLOGY
# SPDX-License-Identifier: MIT
"""`mushin.show`: a dependency-free, offline view of a sweep directory.

Reads each cell's status sidecar (its swept-param ``combo`` and ``status``) and
metrics sidecar directly: pure JSON, so it works mid-sweep and needs neither
a Hydra composition nor xarray. The sweep's ``multirun.yaml``, read as
written, names its latest run, whose cells are the ones every view lists
(`mushin._sweep_io.latest_run_dirs`, the rule `load_from_dir` reloads by),
and gives ``show`` that run's progress. Handy for watching a live sweep or
eyeballing a finished one before committing to the full ``to_xarray``
load."""

from __future__ import annotations

import math
import warnings
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from ._console import echo
from ._hydra import BASIC_SWEEPER as _BASIC_SWEEPER
from ._sweep_io import (
    PROVENANCE_FILE,
    SNAPSHOT_CONFIG,
    SNAPSHOT_DIR,
    SNAPSHOT_HYDRA,
    multirun_path,
    snapshot_path,
)


def _ordered_union(dicts: list[dict]) -> list[str]:
    """Keys across ``dicts`` in first-seen order (preserves sweep-axis and
    metric ordering rather than sorting alphabetically)."""
    return list(dict.fromkeys(k for d in dicts for k in d))


def _fmt(v: Any) -> str:
    """Render one table cell compactly."""
    if v is None:
        return ""
    if isinstance(v, bool):
        return str(v)
    if isinstance(v, float):
        return "nan" if v != v else f"{v:.6g}"
    if isinstance(v, int | str):
        return str(v)
    if isinstance(v, list | tuple):
        return _fmt(v[0]) if len(v) == 1 else f"[{len(v)} values]"
    return str(v)


@dataclass(frozen=True)
class _Latest:
    """What a sweep dir's ``multirun.yaml`` says of the latest run in it,
    read once per view (`_latest_run`): ``cfg``, the file as `load_yaml`
    reads it (None without a readable one); ``run_id``, the run it names (None
    when it names none: a sweep from before runs were named, or no file);
    ``hydra``, its ``hydra`` node as written (None without one);
    ``output_subdir``, the folder of each job's Hydra snapshot, as
    `load_from_dir` reads it (None for ``hydra.output_subdir=null``); and
    ``started``, the file's mtime (None without a file)."""

    cfg: Any = None
    run_id: str | None = None
    hydra: dict | None = None
    output_subdir: str | None = SNAPSHOT_DIR
    started: float | None = None


def _latest_run(root: Path, stacklevel: int, within=None) -> _Latest:
    """``root/multirun.yaml``'s `_Latest`. No file names no run (a dir of
    hand-written cells, or a run killed before its sweeper wrote the file).
    One that cannot be read names none either, with a warning, placed
    ``stacklevel`` frames up from here (at the view's caller): the views
    then scope the dir as a sweep from before runs were named, and ``show``
    prints no progress line. One that ``within`` fails (`_scan`'s, the MCP
    server's ``--root``, which a symlink must not lead out of) is not read,
    and names none, with no warning: the server says so itself."""
    from omegaconf import OmegaConf

    from ._console import warn_best_effort
    from ._hydra import YamlReadError
    from ._hydra_yaml import hydra_run_stamp
    from ._sweep_io import multirun_output_subdir, read_multirun

    path = multirun_path(root)
    if within is not None and not within(path):
        return _Latest()
    try:
        started = path.stat().st_mtime
        cfg = read_multirun(root)
        # As a reload reads it (`multirun_output_subdir`), so the two look
        # for the same snapshots, and neither reads a file that does not say.
        output_subdir = multirun_output_subdir(cfg, root)
    except (FileNotFoundError, NotADirectoryError):
        return _Latest()
    # A file that is there and cannot be read (no permission, cut short
    # while the sweeper wrote it, damaged), or holds no `hydra` node, part
    # of what Hydra writes, or an `output_subdir` that does not resolve:
    # what it would scope is unknown. `show` raised for each of those.
    except (OSError, YamlReadError) as error:
        warn_best_effort(
            f"{str(path)!r} could not be read ({type(error).__name__}: {error}), "
            "so the latest run in this sweep dir is unknown: the views list the "
            "cells its manifest lists (every cell, without one), as for a sweep "
            "from before runs were named, and `show` prints no progress line.",
            stacklevel=stacklevel,
        )
        return _Latest()
    return _Latest(
        cfg=cfg,
        run_id=hydra_run_stamp(cfg),
        hydra=OmegaConf.to_container(cfg.hydra, resolve=False),
        output_subdir=output_subdir,
        started=started,
    )


def _manifest_mtime(root: Path, manifest=None) -> float:
    """The mtime of the sweep's manifest, or 0.0 when none is usable
    (missing, corrupt, wrong shape, no cells): ``best(over=)`` then cannot
    take the sweep as finished. ``manifest`` is the manifest as
    `Manifest.load_or_new` reads it, for a caller that has read it."""
    from ._sweep_io import MANIFEST_FILE, Manifest

    if manifest is None:
        manifest = Manifest.load_or_new(root, [])
    if not manifest.cells:
        return 0.0
    try:
        return (root / MANIFEST_FILE).stat().st_mtime
    except FileNotFoundError:  # removed since it was read: none to go by
        return 0.0


def _read_cells(root, *, stacklevel: int = 3) -> list[dict]:
    """Scan a sweep ``root`` and return one dict per cell of its latest
    run: ``{"combo", "status", "metrics", "dir", "status_mtime"}`` (``dir`` is
    the job dir Path, ``status_mtime`` its status sidecar's mtime, 0.0 if
    unknown). Not a row of another run (`_scan`'s ``another_run``): `diff`
    and `export.table` compare and export the latest run's results, which a
    record another run wrote in one of its dirs is not.
    Reads the per-cell JSON sidecars, and a cell's ``.hydra/hydra.yaml`` as
    text when its record is older than it: no Hydra/xarray. Raises
    ``FileNotFoundError`` if ``root`` is not a directory.

    Only the latest run's cells are listed: the dirs
    `mushin._sweep_io.latest_run_dirs` gives, by the run ``multirun.yaml``
    names (its records and Hydra snapshots name it), the rule `load_from_dir`
    reloads by, so a view and a reload list the same cells. An earlier run's
    dir left in a reused ``working_dir`` is not listed, whatever cell it
    holds, until the latest run records a cell there. A sweep from before
    runs were named is scoped by its manifest, else by its grid's size; a
    dir of hand-written cells with neither is not scoped: every cell in it
    is listed. A dir of the latest
    run whose record is older than its Hydra snapshot and another run's
    (`record_of_another_run`: its job died before its first record) gives
    its record no row, as a cell that wrote nothing; but when the run's
    manifest calls the dir's cell failed (`run_failed_cell`), as a reload
    then lists it, the cell is a failed row (`_manifest_row`), and so
    is it beside a late record of an earlier run. A cell two dirs hold (a
    copy of a cell dir) is listed once, from the dir every reader reads for
    it (`mushin._sweep_io.one_dir_per_cell`), with a warning.

    ``stacklevel`` is a warning's from here (about an unreadable
    ``multirun.yaml``), placing it at the view's caller: `diff` and
    `export.table` call this."""
    cells, _ = _scan(root, stacklevel=stacklevel + 1)
    return [c for c in cells if not c["another_run"]]


def _scan(
    root,
    *,
    mtimes: bool = False,
    records: list | None = None,
    latest: _Latest | None = None,
    stacklevel: int = 3,
    within=None,
    outside: list | None = None,
    lost: list | None = None,
) -> tuple[list[dict], float]:
    """``_read_cells`` plus the mtime of the sweep's manifest (0.0 when none
    is usable, `_manifest_mtime`), read once so the two never disagree. Each
    cell's record and Hydra snapshot are stat'ed (their ages), and the
    snapshot is read only when it is the newer. ``mtimes`` records every
    cell's ``status_mtime`` (``best(over=)`` reads it); otherwise the field
    is 0.0, as is ``snapshot_mtime``, its Hydra snapshot's (which a cell's
    files of its run all come after). Each cell also carries its record's
    ``run_id``, ``job_num``,
    ``job_id`` and ``job`` (the ``submitit`` entry naming its job, or None),
    and ``another_run``: True for a record of another run than the latest
    in a dir of the latest run, newer than its snapshot there
    (`judge_record`'s ``late``: a late job of an earlier run, or a copy that
    did not keep the files' times). Such a row is not the latest run's
    result, which a reload, `collect` and the MCP server give that dir none
    of: ``show`` lists it as that run's row, while `best`, `diff`,
    `export.table` and the MCP server's ``get_failures`` leave it out.

    ``latest`` is the root's `_Latest`, for a caller that has read it;
    else it is read here, with a warning's ``stacklevel`` from here (`best`
    calls this).

    ``records``, when given, collects ``{"run_id", "job_num", "job_id",
    "combo", "dir"}`` of every record read, the ones the scan then leaves
    out included: whether a launch's job ran is told by its record, which
    may be one of an earlier run, or of a dir another run took since
    (`_queued`).

    ``within``, when given, is a test of a path (the MCP server's
    ``--root``, which a symlink must not lead out of): a dir it fails, or
    whose record, metrics file or Hydra snapshot it fails, is not read, and
    is left out as a dir that holds no cell; a multirun.yaml or manifest it
    fails is not read either, and the sweep is scoped as one without it
    (the server names such a file itself). ``outside``, when given,
    collects each such dir with the files ``within`` failed (the dir itself
    among them, when it did), so the server can say which cells it did not
    judge, and why.

    ``lost``, when given, collects the key of each cell the latest run's
    manifest lists completed whose dir holds no record (`lost_records`):
    no row is its, and the scan warns of it. `show` counts it not started."""
    from ._resume import STATUS_FILE
    from ._sweep_io import (
        MANIFEST_FILE,
        METRICS_FILE,
        Manifest,
        Recordless,
        cell_dirs,
        cell_name,
        combo_key,
        failed_in_anothers_dir,
        job_override_texts,
        judge_record,
        latest_run_dirs,
        lost_records,
        lost_records_text,
        read_recorded_metrics,
        read_without_record,
        recorded_override_texts,
        run_failed_cell,
    )
    from .workflows import _grid_elements

    root = Path(root)
    if not root.is_dir():
        raise FileNotFoundError(f"sweep directory not found: {root}")
    if latest is None:
        latest = _latest_run(root, stacklevel + 1, within)
    # Read once, for its time, for the cells only it calls failed and for
    # the dirs it lists (`latest_run_dirs`, which is handed it); not through
    # a symlink out of ``within``, as no other file is.
    if within is None or within(root / MANIFEST_FILE):
        manifest = Manifest.load_or_new(root, [])
    else:
        manifest = Manifest(root, [])
    manifest_mtime = _manifest_mtime(root, manifest)

    def snapshot_of(d: Path) -> Path | None:
        return snapshot_path(d, SNAPSHOT_HYDRA, latest.output_subdir)

    def readable(d: Path) -> bool:
        if within is None:
            return True
        files = [d, d / STATUS_FILE, d / METRICS_FILE, snapshot_of(d)]
        out = [f for f in files if f is not None and not within(f)]
        if out and outside is not None:
            outside.append((d, out))
        return not out

    # The sweep's cell dirs at any depth, in number order (`cell_dirs`,
    # which a reload finds its job dirs by too), not the store where a
    # resume sets cells aside (`.mushin/`).
    dirs = [p for p in cell_dirs(root, latest.output_subdir) if readable(p)]
    # The one rule `load_from_dir` reloads by: a view lists no dir a reload
    # would not read, and none it would read is missing.
    ours = set(
        latest_run_dirs(
            root,
            dirs,
            output_subdir=latest.output_subdir,
            run_id=latest.run_id,
            multirun_cfg=latest.cfg,  # read once: not again, nor warned twice
            manifest=manifest,
        )
    )
    cells: list[dict] = []
    refused: list[str] = []
    unnamed: list[str] = []  # dirs whose snapshot does not say their cell
    # What each swept element's job ran with, as its sweeper wrote it: a
    # dir's own overrides name its cell by these, as a reload keys it
    # (`_grid_elements`). None without a multirun.yaml to read them from.
    grid = _grid_texts(latest.cfg)
    ignored: list[str] = []
    for d in dirs:
        # The judgement every reader takes (`judge_record`): a cell is the
        # one its record names, even beside another run's snapshot.
        judged = judge_record(d, snapshot_of(d), latest_run=latest.run_id)
        s = judged.record
        has_cell = isinstance(s, dict) and isinstance(s.get("combo"), dict)
        if has_cell and records is not None:
            fields = {k: s.get(k) for k in ("run_id", "job_num", "job_id")}
            records.append({**fields, "combo": s["combo"], "dir": d})
        if d not in ours:
            continue  # an earlier run's cell, or one of no run named
        reading = None
        names_none = False
        sub = latest.output_subdir
        if (not judged.stands or s is None) and sub is not None:
            # No record of its cell stands: only its Hydra snapshot can say
            # which cell the dir ran (`job_override_texts`), as a reload keys
            # it. One that cannot names no cell in any reader: no row the
            # manifest gives, and its grid cell is not run. A dir with no
            # snapshot at all is no job's, as a reload finds them: nothing
            # to warn of. Its files are read within --root, as the dir's own.
            snapshot = snapshot_path(d, output_subdir=sub)
            if not snapshot.is_dir():
                names_none = True
            else:
                texts, why = job_override_texts(snapshot, within=within)
                if texts is None:
                    names_none = True
                    unnamed.append(
                        f"{str(d)!r} (overrides.yaml: {_first_line(why[0])}; "
                        f"hydra.yaml: {_first_line(why[1])})"
                    )
                elif grid is not None and _grid_elements(texts, grid, grid) is None:
                    # Overrides that name no cell of the grid (none of an
                    # axis's elements, or two) name none here either, as in a
                    # reload; before, the dir was listed by the manifest's
                    # entry for it, or silently not at all.
                    names_none = True
                    unnamed.append(
                        f"{str(d)!r} (its overrides name no cell of the grid: "
                        f"{texts!r:.80})"
                    )
        if names_none:
            pass  # no row the manifest gives; a late record keeps its own
        elif not judged.stands:
            # No record of the dir's cell stands: its job died after Hydra's
            # snapshot and before its first record, over an earlier run's,
            # or a late job of an earlier run wrote over it. The run's
            # manifest may call the cell failed, as a reload takes it
            # (`run_failed_cell`): then it is a failed row of the latest
            # run, beside a late record's own row.
            verdict = run_failed_cell(manifest, manifest_mtime, d, snapshot_of(d))
            if verdict is not None:
                reading = Recordless("failed", *verdict, dated=True)
        elif s is None:
            # No record at all: the reading a reload takes too
            # (`read_without_record`): failed by its run's manifest, not run
            # (its job died before its first record: no row), or a cell of a
            # sweep from before records, as its manifest entry gives it.
            reading = read_without_record(manifest, manifest_mtime, d, snapshot_of(d))
            if reading is not None and reading.status == "not run":
                reading = None
        if reading is not None:
            cells.append(_manifest_row(d, reading, latest, manifest, mtimes, within))
        if not has_cell:
            continue
        fields = {k: s.get(k) for k in ("run_id", "job_num", "job_id")}
        if not judged.stands and not judged.late:
            continue  # its job died before its first record: an earlier run's
        # A late record of an earlier run (`judge_record`) is that run's row
        # (`SweepProgress.earlier`), never the latest run's: marked, so
        # `show` labels it and the readers of results skip it.
        status_mtime = snapshot_mtime = 0.0
        if mtimes:
            try:
                status_mtime = (d / STATUS_FILE).stat().st_mtime
            except FileNotFoundError:  # removed since it was read
                status_mtime = 0.0
            snapshot = snapshot_of(d)
            try:
                snapshot_mtime = 0.0 if snapshot is None else snapshot.stat().st_mtime
            except OSError:  # none, or removed since: not known
                snapshot_mtime = 0.0
        status = s.get("status", "pending")
        # Only the metrics file the record wrote (`metrics_not_recorded`),
        # as a reload, the MCP server and a resume take it: beside another
        # one, a completed cell has no result, so it is listed failed; beside
        # one its record says its task never wrote, it completed with none.
        m, not_its = read_recorded_metrics(d, s)
        why = None
        if not_its is not None and not_its.refused:
            status, why = "failed", not_its.why
            refused.append(f"cell {combo_key(s['combo'])!r}: {why}")
        elif not_its is not None:
            ignored.append(f"cell {combo_key(s['combo'])!r}: {not_its.why}")
        if not isinstance(m, dict):
            m = {}
        cells.append(
            {
                "combo": s["combo"],
                "status": status,
                "metrics": m,
                "dir": d,
                "status_mtime": status_mtime,
                "snapshot_mtime": snapshot_mtime,
                **fields,
                "job": s["submitit"] if isinstance(s.get("submitit"), dict) else None,
                # The job's own overrides, which tell two cells of one combo
                # apart (`_pairs`).
                "overrides": recorded_override_texts(s),
                "refused": why,
                "another_run": judged.late,
                "by_manifest": False,
                "dated": False,
            }
        )
    if refused:
        from ._console import warn_best_effort

        warn_best_effort(
            f"{len(refused)} completed cell(s) of the sweep in {str(root)!r} have "
            "no result: "
            + "; ".join(refused[:5])
            + (" ..." if len(refused) > 5 else "")
            + ". Each is listed failed, with no metrics, and a resume does not "
            "reuse that file.",
            stacklevel=stacklevel,
        )
    if unnamed:
        from ._console import warn_best_effort

        warn_best_effort(
            f"{len(unnamed)} cell dir(s) of the sweep in {str(root)!r} hold no "
            "record of their cell that stands, and their Hydra snapshot does not "
            "say which cell they ran, so each names no cell: none is listed, and "
            "a reload counts its grid cell not run: "
            + "; ".join(unnamed[:5])
            + (" ..." if len(unnamed) > 5 else ""),
            stacklevel=stacklevel,
        )
    if ignored:
        from ._console import warn_best_effort

        warn_best_effort(
            f"{len(ignored)} completed cell(s) of the sweep in {str(root)!r} have "
            "a metrics file their record says they never wrote: "
            + "; ".join(ignored[:5])
            + (" ..." if len(ignored) > 5 else "")
            + ". Each is listed completed, with no metrics.",
            stacklevel=stacklevel,
        )
    # A completed cell of the run whose record is gone has no row above (no
    # reader takes a metrics file no record vouches for), and the run's
    # manifest still counts it completed: said, not dropped in silence. One
    # that has a row after all is not lost: a record in another dir names
    # it (its dir moved since, or an earlier run's in a reused working_dir).
    # An empty combo is a cell too: a run with no swept axis has one, which
    # its manifest keys "".
    listed = {combo_key(c["combo"]) for c in cells if isinstance(c.get("combo"), dict)}
    # A cell the run failed in a dir another of its cells holds, which has
    # no dir of its own (`failed_in_anothers_dir`): a failed row of the run,
    # in that dir, with the manifest's error, as the run and a reload list
    # it. It had no row, while the progress line counted it failed.
    held = {
        cell_name(root, c["dir"]): combo_key(c["combo"])
        for c in cells
        if not c["another_run"] and isinstance(c.get("combo"), dict)
    }
    for key, entry in failed_in_anothers_dir(manifest, latest.run_id, held).items():
        if key not in listed and (within is None or within(root / entry["dir"])):
            cells.append(_failed_in_anothers_dir_row(root / entry["dir"], key, latest))
            listed.add(key)
    gone = lost_records(manifest, latest.run_id, within=within, known=listed)
    if lost is not None:
        lost.extend(key for key, _ in gone)
    if gone:
        from ._console import warn_best_effort

        warn_best_effort(
            lost_records_text(root, gone)
            + ", so none of them is listed, a reload counts each not run, and a "
            "resume runs it again.",
            stacklevel=stacklevel,
        )
    return _one_row_per_cell(cells, latest), manifest_mtime


def _one_row_per_cell(cells: list[dict], latest: _Latest) -> list[dict]:
    """``cells`` (`_scan`'s rows, in dir order) with one row of the latest
    run per cell key: where two of its dirs key one cell (two swept values
    their jobs received as one, which run() refuses, from an earlier
    mushin), the cell is the last of its jobs, as the sweep's manifest lists
    it and a reload and a run take it. Only where the sweep's multirun.yaml
    says what it swept, no swept value interpolated: two cells of an
    interpolated swept override may share a value and stay two by their job
    numbers (#386), and without the overrides nothing says which this is. A
    fixed override's interpolation (``tag=${oc.env:TAG}``) names no cell, so
    the rows are still one per cell (round 14, M8). Never a row of another
    run, which is its own, nor a row whose record names no swept value (a
    `BaseWorkflow` records an empty combo for every cell), which no key
    tells from another: each stays (round 15, N2)."""
    from ._sweep_io import combo_key

    overrides = (latest.hydra or {}).get("overrides")
    task = overrides.get("task") if isinstance(overrides, dict) else None
    if not (isinstance(task, list) and task):
        return cells
    swept = {name for c in cells if not c["another_run"] for name in c["combo"]}
    for override in map(str, task):
        key = override.partition("=")[0].strip().lstrip("+~")
        # A packaged key (`group@pkg`) is judged swept: what it names in a
        # cell's combo is not read here.
        if "${" in override and ("@" in key or key in swept):
            return cells
    keyed = [not c["another_run"] and bool(c["combo"]) for c in cells]
    last = {combo_key(c["combo"]): i for i, c in enumerate(cells) if keyed[i]}
    return [
        c
        for i, c in enumerate(cells)
        if not keyed[i] or last[combo_key(c["combo"])] == i
    ]


def _first_line(error: BaseException) -> str:
    """An error as one short line, for a warning that lists several."""
    text = f"{type(error).__name__}: {error}".strip().splitlines()
    return (text[0] if text else type(error).__name__)[:120]


def _combo_of_key(key: str) -> dict[str, str]:
    """The combo a manifest's ``key`` (`combo_key`) names, each value as its
    text, which is all a key keeps of it: ``combo_key`` of the result is
    ``key`` again, so it keys and aligns as the cell does."""
    import re

    def text(part: str) -> str:
        # `_esc`'s escapes, undone in one pass, so none is undone twice.
        codes = {"25": "%", "3D": "=", "2C": ","}
        return re.sub(r"%(25|3D|2C)", lambda m: codes[m.group(1)], part)

    combo: dict[str, str] = {}
    for part in key.split(",") if key else ():
        name, _, value = part.partition("=")
        combo[text(name)] = text(value)
    return combo


def _snapshot_combo(
    d: Path, sub: str, key: str, within=None, order: Sequence[str] = ()
) -> dict:
    """The combo of the cell the manifest's ``key`` names in dir ``d``,
    which holds no record of it (`_manifest_row`): its swept values
    as its Hydra snapshot (``d/<sub>/config.yaml``, and ``hydra.yaml``'s
    config-group choices) writes them, unresolved but for a swept dict
    (`_dict_as_received`), when they key as ``key`` does, so they are the
    cell's own values, as typed as a record's; else (a swept value written
    as an interpolation, a file that cannot be read or lies outside
    ``within``) the key's text (`_combo_of_key`).
    Either way in ``order`` (the manifest's ``params``, the grid's order, as
    a record holds them), not the key's, which is sorted by name: the views
    take their columns' order from their rows'."""
    combo = _snapshot_values(d, sub, key, within)
    ranked = [p for p in order if p in combo] + [p for p in combo if p not in order]
    return {p: combo[p] for p in ranked}


def _snapshot_values(d: Path, sub: str, key: str, within=None) -> dict:
    """`_snapshot_combo`'s values, in the key's order."""
    from omegaconf import OmegaConf

    from ._hydra import YamlReadError, load_yaml
    from ._hydra_yaml import hydra_choices, load_hydra_record
    from ._sweep_io import combo_key

    text = _combo_of_key(key)
    config = snapshot_path(d, SNAPSHOT_CONFIG, sub)
    if within is not None and not within(config):
        return text
    try:
        cfg = load_yaml(config)
        tree = OmegaConf.to_container(cfg, resolve=False)
    except (OSError, YamlReadError, ValueError):
        return text
    if not isinstance(tree, dict):
        return text

    def value(name: str) -> Any:
        # A literal flat key first, then a nested path, as a run reads a
        # swept value (`workflows._read_swept_value`).
        if name in tree:
            return tree[name]
        node: Any = tree
        for part in name.split("."):
            if not isinstance(node, dict) or part not in node:
                return None
            node = node[part]
        return node

    combo = {name: value(name) for name in text}
    if any(isinstance(v, dict) for v in combo.values()):
        # A config-group axis keys by its chosen option, which hydra.yaml
        # records (`runtime.choices`), not by the composed sub-config.
        try:
            record = load_hydra_record(snapshot_path(d, SNAPSHOT_HYDRA, sub))
            hydra = record.get("hydra") if isinstance(record, dict) else record.hydra
            choices = hydra_choices(hydra) or {}
        except Exception:  # noqa: BLE001 - no choices to read: the key's text
            return text
        # Any other dict is a swept dict merged into its key's default: the
        # value its job received, its interpolations resolved where they
        # resolve offline, as a reload reads it from this snapshot
        # (`workflows._node_as_read`), so the two name the cell alike (#447).
        # So is a dict on a group the job chose no option of, which Hydra
        # records as a choice of None (the defaults list's `optim: null`).
        combo = {
            n: (
                (
                    choices[n]
                    if choices.get(n) is not None
                    else _dict_as_received(cfg, n, v, record)
                )
                if isinstance(v, dict)
                else v
            )
            for n, v in combo.items()
        }
    try:
        same = combo_key(combo) == key
    except Exception:  # noqa: BLE001 - a value whose str() raises keys nothing
        same = False
    return combo if same else text


def _grid_texts(multirun_cfg: Any) -> dict[str, list[str]] | None:
    """`workflows._grid_job_texts` of a sweep's multirun.yaml, as `_latest_run`
    read it; None where it holds no overrides to read them from."""
    from omegaconf import OmegaConf

    from .workflows import _grid_job_texts

    if multirun_cfg is None:
        return None
    try:
        task = OmegaConf.select(multirun_cfg, "hydra.overrides.task")
        return None if task is None else _grid_job_texts(task)
    except Exception:  # noqa: BLE001 - a multirun.yaml that does not say: no grid
        return None


def _dict_as_received(cfg: Any, name: str, written: dict, job_hydra: Any) -> Any:
    """Swept dict ``name`` of a job's snapshot config ``cfg`` as a reload
    reads it (`workflows._read_swept_value`, `workflows._node_as_read`): its
    interpolations resolved (a default's ``lr: ${base_lr}``), one that reads
    Hydra's `hydra` resolver against the job's own HydraConfig, as the
    snapshot's ``hydra.yaml`` (``job_hydra``) records it (#465), the value
    its job received; or, where they do not resolve offline, as written,
    which is ``written``."""
    from .workflows import _node_as_read

    try:
        return _node_as_read(cfg, name, job_hydra)[0]
    except Exception:  # noqa: BLE001 - a node that cannot be read: as written
        return written


def _manifest_row(d: Path, reading, latest: _Latest, manifest, mtimes: bool, within):
    """The row of the cell dir ``d`` held, which no record of it stands for
    and which the sweep's ``manifest`` gives as ``reading`` (`Recordless`:
    `run_failed_cell`'s failure, or the status of a cell of a sweep from
    before records, `read_without_record`), as a reload reads it: its
    status, its metrics file's metrics when it completed (a cell of a sweep
    from before records), its combo from the dir's snapshot
    (`_snapshot_combo`), and ``status_mtime`` the snapshot's (with
    ``mtimes``). ``by_manifest`` marks the row as the manifest's word, and
    ``dated`` says the manifest is the snapshot's run's, so its error
    describes this attempt (`get_failures`)."""
    from ._sweep_io import read_recorded_metrics

    sub = str(latest.output_subdir)
    status_mtime = 0.0
    if mtimes:
        try:
            status_mtime = snapshot_path(d, SNAPSHOT_HYDRA, sub).stat().st_mtime
        except OSError:  # removed since it was read
            status_mtime = 0.0
    metrics: Any = {}
    if reading.status == "completed":
        metrics, _ = read_recorded_metrics(d, None)
    return {
        "combo": _snapshot_combo(d, sub, reading.key, within, manifest.params),
        "status": reading.status,
        "metrics": metrics if isinstance(metrics, dict) else {},
        "dir": d,
        "status_mtime": status_mtime,
        "snapshot_mtime": status_mtime,
        "run_id": latest.run_id,
        "job_num": None,
        "job_id": None,
        "job": None,
        "refused": None,
        "another_run": False,
        "by_manifest": True,
        "dated": reading.dated,
    }


def _failed_in_anothers_dir_row(d: Path, key: str, latest: _Latest) -> dict:
    """The row of the cell the manifest's ``key`` names, which the latest
    run failed in dir ``d``, held by another of its cells
    (`_sweep_io.failed_in_anothers_dir`): failed, with no metrics, the
    manifest's word (``by_manifest``) on this run (``dated``). Its combo is
    each swept value as the grid's element of that text, typed (`_typed`).
    ``held_by_another`` says the dir's files are another cell's (its
    traceback, its Hydra snapshot)."""
    return {
        "combo": _typed(key, latest),
        "status": "failed",
        "metrics": {},
        "dir": d,
        "status_mtime": 0.0,
        "snapshot_mtime": 0.0,
        "run_id": latest.run_id,
        "job_num": None,
        "job_id": None,
        "job": None,
        "overrides": None,
        "refused": None,
        "another_run": False,
        "by_manifest": True,
        "dated": True,
        "held_by_another": True,
    }


def _typed(key: str, latest: _Latest) -> dict:
    """The combo a manifest's ``key`` names, each value as the element of
    the grid of the sweep's multirun.yaml (``latest``) that keys as it
    does, parsed as Hydra parses its override, so it is typed as a record's
    (an int, a float); else as its text (`_combo_of_key`). In the grid's
    order."""
    from ._sweep_io import combo_key
    from .workflows import MultiRunMetricsWorkflow

    text = _combo_of_key(key)
    grid = _grid_texts(latest.cfg) or {}
    combo: dict[str, Any] = {}
    for name in [*(n for n in grid if n in text), *(n for n in text if n not in grid)]:
        combo[name] = text[name]
        for written in grid.get(name, ()):
            try:
                value = MultiRunMetricsWorkflow._parse_overrides([written]).get(name)
                same = combo_key({name: value}) == combo_key({name: text[name]})
            except Exception:  # noqa: BLE001 - an element that does not parse: its text
                continue
            if same:
                combo[name] = value
                break
    return combo


def _loose_key(combo: dict) -> str:
    """``combo_key`` with each integral float as an int: a launch holds a
    swept ``lr=1`` as typed, while a float field's record holds 1.0."""
    from ._sweep_io import combo_key

    return combo_key(
        {
            k: int(v) if isinstance(v, float) and v.is_integer() else v
            for k, v in combo.items()
        }
    )


def _warn_sending(root: Path) -> None:
    """Warn of each sending record under ``root`` (`_jobs.record_sending`):
    a run sending jobs, or stopped while it sent them, has not named them,
    so no row lists their cells as queued."""
    from ._jobs import read_sendings, sending_lines

    records, bad = read_sendings(root)
    if not (records or bad):
        return
    from ._console import warn_best_effort

    listed = "".join(f"\n  - {line}" for line in sending_lines(records, bad))
    warn_best_effort(
        "mushin.show: a run is sending jobs, or stopped while it sent them, "
        "before it recorded which: no row lists their cells as queued, though "
        f"they may be.{listed}",
        stacklevel=None,
    )


def _queued(root, cells: list[dict], records: list[dict]) -> tuple[list[dict], set]:
    """The rows of the cells whose jobs a launch submitted and that have not
    started (#345), and the indices of the rows in ``cells`` they replace.
    ``cells`` and ``records`` are `_scan`'s.

    A job number named by two launches (two live drivers, or a leftover
    launch and a resume) is decided by the newer launch file, or, on one
    mtime, by the later file name, so the result is deterministic. For that
    launch L (of run R, written at t) and its cell (job number n, job id j):

    1. A record of run R naming number n, or job j when L names j for this
       cell alone (any of ``records``), means L's job ran: no queued row,
       and that record's row stands. A job that runs several cells in turn
       gives them one id, which then says only that the job started, not
       which of its cells it reached: those cells are matched by number. A
       record that names such an id but no number (one whose config-group
       choices could not be recorded) retires none of them, and rule 2
       reads only other runs' records, so its cell is listed queued beside
       that record's row.
    2. The cell's records of other runs: those in dir ``n`` that name number
       n, and, for a custom ``hydra.sweep.subdir``, those whose combo is the
       launch's under `_loose_key`. Only other runs': the combo could match
       another cell of R. If one is newer than t, the cell was rerun, reused
       or cached after L, which is a killed driver's leftover launch: that
       record's row stands. Not a record of a run whose own launch file is
       older than L's: that run launched before L, and its record is its
       late job's, not a rerun's.
    3. Otherwise the cell is queued, and its row replaces those records'
       rows, all older than L. A record and a launch of one mtime count so:
       a resume within a coarse mtime tick (1 s on some filesystems) of the
       run before it has launched after it.

    A launch is not read when it is local, from this host, none of its
    jobs' processes lives, and no driver still waits on it (a killed or
    interrupted driver's: `ended_locally`). A launch of ``run(wait=False)``
    is always read: its file is left for `mushin.collect`, which records
    the cells whose jobs ended without a record, so until then such a cell
    is queued, as a SLURM job's is. A dir is "``n``" by its
    `cell_name`, its path under the root, so a nested subdir's dir whose
    last part is ``n`` is not."""
    from collections import Counter, defaultdict

    from ._jobs import ended_locally, read_launches
    from ._resume import STATUS_FILE
    from ._sweep_io import cell_name

    launches, _ = read_launches(root)
    # Each run's first launch, for rule 2: a run whose launch file is older
    # than L's ran before L.
    first_launched: dict = {}
    for launch in launches:
        at = first_launched.get(launch.run_id)
        first_launched[launch.run_id] = (
            launch.mtime_ns if at is None else min(at, launch.mtime_ns)
        )
    newest = {}
    for launch in sorted(launches, key=lambda x: (x.mtime_ns, x.path.name)):
        if launch.detached or not ended_locally(launch):
            for cell in launch.cells:
                newest[cell.num] = (launch, cell)
    if not newest:
        return [], set()
    # The job ids each launch names for more than one of its cells, counted
    # over all of them (not only the cells it decides), for rule 1.
    shared: dict = {}
    for launch, _ in newest.values():
        if id(launch) not in shared:
            counts = Counter(c.job_id for c in launch.cells)
            shared[id(launch)] = {j for j, n in counts.items() if n > 1}

    # Indexed, as a launch and the records can each name thousands of cells.
    ran, in_own_dir, by_key = set(), defaultdict(list), defaultdict(list)
    for r in records:
        # Only as written (a str): a hand-edited value may not even hash.
        run, num = (r["run_id"] if isinstance(r["run_id"], str) else None), _job_num(r)
        if run is not None and isinstance(r["job_id"], str):
            ran.add((run, r["job_id"]))
        if run is not None and num is not None:
            ran.add((run, num))
        if num is not None and cell_name(root, r["dir"]) == str(num):
            in_own_dir[num].append(r)
        key = _loose_key_or_none(r["combo"])
        if key is not None:
            by_key[key].append(r)

    def written_after(record: dict, t: int) -> bool:
        # `show` scans without each record's mtime; rule 2 needs a few.
        try:
            return (record["dir"] / STATUS_FILE).stat().st_mtime_ns > t
        except OSError:  # removed since: it retires nothing
            return False

    rows, replaced = [], set()
    for num in sorted(newest):
        launch, cell = newest[num]
        by_job = cell.job_id not in shared[id(launch)] and (
            (launch.run_id, cell.job_id) in ran
        )
        if by_job or (launch.run_id, num) in ran:
            continue  # rule 1
        key = _loose_key_or_none(cell.combo)
        mine = in_own_dir[num] + (by_key[key] if key is not None else [])
        matched = {id(r): r for r in mine if r["run_id"] != launch.run_id}
        # A record of a run that launched before L is that run's late job,
        # not a rerun after L: it retires nothing (#403).
        later = [
            r
            for r in matched.values()
            if not first_launched.get(r["run_id"], launch.mtime_ns) < launch.mtime_ns
        ]
        if any(written_after(r, launch.mtime_ns) for r in later):
            continue  # rule 2
        rows.append(
            {
                "combo": dict(cell.combo),
                "status": "queued",
                "metrics": {},
                "dir": None,
                "status_mtime": 0.0,
                "run_id": launch.run_id,
                "job": {"job_id": cell.job_id},
            }
        )
        replaced |= {r["dir"] for r in matched.values()}
    return rows, {i for i, c in enumerate(cells) if c["dir"] in replaced}


def _loose_key_or_none(combo: dict) -> str | None:
    try:
        return _loose_key(combo)
    except Exception:  # noqa: BLE001 - a value whose str() raises keys nothing
        return None


def _job_num(record: dict) -> int | None:
    # Not a bool: a record holds a job number only as Hydra writes it.
    num = record["job_num"]
    return num if type(num) is int else None


def _free_name(name: str, taken: set, suffix: str) -> str:
    """``name``, with ``" <suffix>"`` appended until no name in ``taken`` is
    the same: a row is a dict, so two columns of one name keep one value and
    the header repeats (#306)."""
    while name in taken:
        name = f"{name} {suffix}"
    return name


#: The columns ``show`` adds after ``status`` with ``jobs=True`` (#345).
_JOB_COLUMNS = ("job", "host", "logs")


def _metric_column_names(
    param_cols: list[str], metric_cols: list[str], reserved=("status",)
) -> dict:
    """Column name per metric. A metric named like a swept-param column or
    one of ``reserved`` (the columns ``show`` adds: ``status``, and the job
    columns with ``jobs=True``) becomes ``"<name> (metric)"`` (e.g. a task
    reporting the effective ``lr`` alongside a swept ``lr``), and that name
    is kept clear of every other column, so even a metric already named
    ``"lr (metric)"`` keeps its value."""
    reserved = set(param_cols) | set(reserved)
    taken = reserved | set(metric_cols)
    names = {}
    for m in metric_cols:
        names[m] = (
            _free_name(f"{m} (metric)", taken, "(metric)") if m in reserved else m
        )
        taken.add(names[m])
    return names


def _apply_metric_filter(
    metrics: list[str] | None, metric_cols: list[str]
) -> list[str]:
    """Restrict/reorder metric columns to ``metrics``. Unknown names raise
    (like ``sort=`` does) (a typo silently dropping a column is worse) and
    the caller's requested order is honored, with repeats deduplicated (a
    duplicate CSV header would be mangled by downstream consumers)."""
    if metrics is None:
        return metric_cols
    unknown = [m for m in metrics if m not in set(metric_cols)]
    if unknown:
        raise ValueError(
            f"metric column(s) {', '.join(map(repr, unknown))} not found; "
            f"available metrics: {', '.join(metric_cols) or '(none)'}"
        )
    return list(dict.fromkeys(metrics))


@dataclass(frozen=True)
class SweepProgress:
    """How far the latest run on a sweep directory has got: ``show``'s
    ``.progress``, also printed as one line after its table.

    The latest run is the one the directory's ``multirun.yaml`` names: each
    ``run()`` (a resume included) rewrites that file when it launches, and
    every cell record it writes carries its id. The table lists that run's
    cells (as ``load_from_dir`` reloads them), and only they are counted:
    the dirs another run left in a reused ``working_dir`` are not listed
    until this run records a cell in them, so an earlier run's
    ``completed`` cells never make the latest run look further along than
    it is. Until a new
    ``run()`` launches (while its script imports and its arguments are
    checked), and for good if it raises before launching, the latest run is
    still the one before it: compare ``started`` with when the new run was
    started.

    Attributes
    ----------
    run_id : str
        The latest run's id.
    started : datetime
        When it launched (its ``multirun.yaml``'s modification time), in UTC.
    cells : int | None
        The cells of its grid, ``sample=``'s left-out ones included; None
        when the grid cannot be read, or another sweeper than Hydra's basic
        one chose the cells.
    completed, failed, skipped, running, queued : int
        Its cells in each status. A cell a resume or ``cache_dir=`` reused
        counts as ``completed`` once the run reaches it, and one ``sample=``
        or a ``max_total_seconds`` budget left out as ``skipped``. Once the
        run has finished, they are its manifest's verdicts on every cell of
        its grid, which include a cell whose job died before it recorded
        anything, except a completed cell whose metrics file is not its
        record's, which counts failed, as its row says; one whose record
        is gone since, which no reader takes a result of: it counts as not
        started, as a reload counts it not run, with a warning; and two
        cells of an interpolated axis whose values resolve alike, which
        share one verdict and count by their own rows' statuses.
    earlier : int
        Rows in the table that another run wrote, not counted above: a
        ``queued`` row of an earlier run's launch whose job has not started,
        or a dir of this run that holds an earlier run's record newer than
        this run's snapshot there. A late job of an earlier run wrote it
        after this run's job started there, or a copy of the sweep that did
        not keep its files' times (``cp -r``) made the earlier record of a
        job that died before its first record look the newer. A record of a
        mushin from before runs were named counts as an earlier run's.
    finished : bool
        Whether the run ended and wrote its ``mushin_sweep_manifest.json``.
        A run that raised (under the default ``on_error="raise"``, a failed
        cell makes it raise) or was killed writes none, so a run whose
        process has exited unfinished stopped early: its log says why. A
        ``wait=False`` run finishes when ``collect`` gathers it. A workflow
        whose ``jobs_post_process`` writes no manifest (a subclass that
        overrides it) never reads as finished.

    ``done`` is ``completed + failed + skipped``, and ``not_started`` the
    cells of the grid not yet counted (None when ``cells`` is)."""

    run_id: str
    started: datetime
    cells: int | None
    completed: int
    failed: int
    skipped: int
    running: int
    queued: int
    earlier: int
    finished: bool

    @property
    def done(self) -> int:
        return self.completed + self.failed + self.skipped

    @property
    def not_started(self) -> int | None:
        if self.cells is None:
            return None
        return max(self.cells - self.done - self.running - self.queued, 0)

    def __str__(self) -> str:
        # ASCII only: it is printed to consoles of any encoding as it is.
        head = f"run {self.run_id[:8]}, started {self.started:%Y-%m-%d %H:%M} UTC: "
        if self.cells is None:
            head += f"{self.done} cell{'' if self.done == 1 else 's'} done"
        else:
            head += f"{self.done} of {self.cells} cells done"
        kinds = [
            f"{n} {name}"
            for n, name in (
                (self.completed, "completed"),
                (self.failed, "failed"),
                (self.skipped, "skipped"),
            )
            if n
        ]
        if kinds:
            head += f" ({', '.join(kinds)})"
        for n, name in (
            (self.running, "running"),
            (self.queued, "queued"),
            (self.not_started, "not started"),
        ):
            if n:
                head += f", {n} {name}"
        if self.earlier:
            head += (
                "; 1 row is from an earlier run"
                if self.earlier == 1
                else f"; {self.earlier} rows are from earlier runs"
            )
        return head + ("; finished" if self.finished else "; not finished")


_STATUSES = ("completed", "failed", "skipped", "running", "queued")


def _progress(
    root: Path, cells: list[dict], latest: _Latest, lost: list[str] = ()
) -> SweepProgress | None:
    """The latest run's progress over ``cells`` (``show``'s rows before
    rendering, each with its record's ``run_id``), or None when the
    directory names no run (``latest``, its `_Latest`): no readable
    ``multirun.yaml``, or one from before runs were named. ``lost`` are the
    keys of the cells the run's manifest lists completed whose record is
    gone (`_scan`'s), which no reader takes a result of."""
    from ._collect import grid_size
    from ._sweep_io import Manifest, combo_key

    hydra, run_id = latest.hydra, latest.run_id
    if run_id is None or latest.started is None or not isinstance(hydra, dict):
        return None
    counts = dict.fromkeys(_STATUSES, 0)
    earlier = 0
    for c in cells:
        status = c.get("status")
        if c.get("run_id") != run_id:
            earlier += 1
        elif isinstance(status, str) and status in counts:
            counts[status] += 1
    manifest = Manifest.load_or_new(root, [])
    finished = manifest.run_id == run_id
    if finished:
        # The run's verdict on every cell of its grid. A cell whose job died
        # before its first record has no record of this run (the dir keeps
        # another run's, or `_scan` drops it), but the manifest names its
        # failure; and the grid needs no parsing.
        verdicts = {k: v.get("status") for k, v in manifest.cells.items()}
        # A cell the run completed whose metrics file is not the one its
        # record wrote (`_scan`) has no result now: it counts failed, as its
        # row says.
        for c in cells:
            key = combo_key(c["combo"]) if c.get("refused") else None
            if c.get("run_id") == run_id and verdicts.get(key) == "completed":
                verdicts[key] = "failed"
        # A cell the run completed whose record is gone has no result in any
        # reader (a reload counts it not run, a resume runs it again): not
        # counted done, so it is one of the grid's cells not started.
        for key in lost:
            if verdicts.get(key) == "completed":
                verdicts[key] = None
        # The manifest keys cells by their values, so two cells of an
        # interpolated axis whose values resolve alike (`${base_lr}` and
        # 0.1) share an entry, while the table and the dataset keep both
        # (`_one_row_per_cell`). The entry holds the verdict of whichever
        # cell the run recorded last, so the rows of this run under such a
        # key count by their own statuses, as the table shows them (one may
        # have failed and the other completed); every other key counts its
        # verdict once.
        own: dict[str, list] = {}
        for c in cells:
            if c.get("run_id") == run_id and isinstance(c.get("combo"), dict):
                own.setdefault(combo_key(c["combo"]), []).append(c.get("status"))
        counts = dict.fromkeys(_STATUSES, 0)
        size = 0
        for key, verdict in verdicts.items():
            statuses = own[key] if len(own.get(key, ())) > 1 else [verdict]
            size += len(statuses)
            for status in statuses:
                if status in counts:
                    counts[status] += 1
    else:
        sweeper = hydra.get("sweeper")
        target = sweeper.get("_target_") if isinstance(sweeper, dict) else None
        size = grid_size(latest.cfg) if target == _BASIC_SWEEPER else None
    return SweepProgress(
        run_id=run_id,
        started=datetime.fromtimestamp(latest.started, UTC),
        cells=size,
        earlier=earlier,
        finished=finished,
        **counts,
    )


class ShowResult:
    """The result of ``show``: ``rows`` (one dict per cell, keyed by the
    table's column names: the swept params, ``status``, ``run`` when some
    row is another run's than the latest, with ``jobs=True`` ``job``,
    ``host`` and ``logs``, and the metrics) plus a rendered ``table``, and
    ``progress``, the latest run's `SweepProgress` (None for a directory
    whose ``multirun.yaml`` names no run). ``str()`` returns the table.
    ``status`` is the cell status: a swept param of that name is
    ``"status (param)"``, and a metric named like a param or ``status`` is
    ``"<name> (metric)"``; the same holds for ``run`` when the table has
    that column, and with ``jobs=True`` for ``job``, ``host`` and
    ``logs``."""

    def __init__(
        self, rows: list[dict], table: str, progress: SweepProgress | None = None
    ):
        self.rows = rows
        self.table = table
        self.progress = progress

    def __str__(self) -> str:
        return self.table

    def __repr__(self) -> str:
        return self.table

    def __len__(self) -> int:
        return len(self.rows)

    def __iter__(self):
        return iter(self.rows)


def _cell_rows(
    cells: list[dict],
    metrics: list[str] | None,
    *,
    jobs: bool = False,
    runs: bool = False,
) -> tuple[list[str], list[str], list[dict]]:
    """``(param_cols, columns, rows)`` of the cells ``_read_cells`` returns:
    one row per cell, in ``cells`` order, with its swept params, ``status``,
    with ``runs`` the ``run`` column (`_run_label` of a cell's ``run_id``),
    with ``jobs`` the job columns (from a cell's ``job``, the ``submitit``
    entry of its record), and the metric columns ``metrics`` selects
    (``show`` and ``export.table``). ``param_cols`` are the params' column
    names. The ``run`` and job columns are reserved only with ``runs`` and
    ``jobs``, so a param or metric named ``run`` or ``host`` keeps its name
    otherwise, as in an export."""
    added = ["status", *(["run"] if runs else ()), *(_JOB_COLUMNS if jobs else ())]
    params = _ordered_union([c["combo"] for c in cells])
    # Hydra keys hold no space or parentheses, so params cannot clash with
    # each other or with a renamed column; only the added columns are taken.
    param_col = {p: _free_name(p, set(added), "(param)") for p in params}
    param_cols = list(param_col.values())
    metric_cols = _ordered_union([c["metrics"] for c in cells])
    metric_cols = _apply_metric_filter(metrics, metric_cols)
    colname = _metric_column_names(param_cols, metric_cols, added)
    rows: list[dict] = []
    for c in cells:
        row: dict[str, Any] = {param_col[p]: c["combo"].get(p) for p in params}
        row["status"] = c["status"]
        if runs:
            row["run"] = _run_label(c.get("run_id"))
        if jobs:
            job = c.get("job") or {}
            row.update(
                job=job.get("job_id"), host=job.get("host"), logs=job.get("logs")
            )
        for m in metric_cols:
            row[colname[m]] = c["metrics"].get(m)
        rows.append(row)
    columns = [*param_cols, *added, *(colname[m] for m in metric_cols)]
    return param_cols, columns, rows


def _run_label(run_id: Any) -> Any:
    """A row's ``run`` value: the first 8 characters of its run's id, as the
    progress line names a run (`SweepProgress`); None for a record that
    names no run (a mushin's from before runs were named), and a value a
    hand wrote that is not text as it is."""
    return run_id[:8] if isinstance(run_id, str) else run_id


def show(
    root,
    *,
    metrics: list[str] | None = None,
    sort: str | None = None,
    jobs: bool = False,
) -> ShowResult:
    """Read the sweep under ``root`` and return a status/metrics table.

    A cell's ``status`` is ``completed``, ``failed``, ``skipped`` (left out
    by ``sample=``, or by a ``max_total_seconds`` budget that ran out),
    ``running`` (started; also a cell whose process was killed), or, on
    mushin's submitit launchers, ``queued``: its job was submitted and has
    not started. A cell sent to a job again (by a resume) is ``queued`` in
    place of its earlier record until the job starts. Without a submitit
    launcher, a cell that has not started has no row.

    ``queued`` comes from the launch files under ``root/mushin_jobs/``,
    which a driver removes once it has waited on the jobs. A driver killed
    before then leaves its file, and the cells of a SLURM job that never
    started stay ``queued`` until a later run records them (a local one's,
    until its processes have exited).

    After the table, ``show`` prints the latest run's progress (its
    `SweepProgress`, also returned as ``.progress``), for example::

        run 3f2a9c1e, started 2026-11-29 10:02 UTC: 12 of 24 cells done
        (11 completed, 1 failed), 2 running, 10 not started; not finished

    (one line). The latest run is the one ``root/multirun.yaml`` names,
    which each ``run()``, a resume included, rewrites when it launches.
    The table lists its cells, the ones ``load_from_dir`` reloads, and
    ``best``, ``diff`` and ``mushin.export.table`` read the same cells: a
    dir an earlier run left in a reused ``working_dir`` has no row until
    the latest run records a cell in it (a resume records each cell it
    reuses when it reaches it). A cell two dirs hold (a copy of a cell
    dir) has one row, from the dir its manifest lists, else the one with
    the newest record, and a warning names the others. A dir of the latest
    run can hold a record another run wrote after this run's job started
    there (a late job of an earlier run, or a copy of the sweep that did not
    keep its files' times): ``show`` lists it as that run's row, counted
    under ``earlier``, while ``best``, ``diff``, ``mushin.export.table``, a
    reload, ``collect`` and the MCP server give that dir no result. When a
    row is another run's (such a row, or a ``queued`` row of an earlier
    run's launch), the table has a ``run`` column after ``status``, naming
    the run of each row by the first 8 characters of its id, as the
    progress line does (empty for a record from a mushin before runs were
    named). A cell of the latest run that no record of it stands for (its
    job died after Hydra's snapshot and before its first record, or a late
    record of an earlier run took its dir), which the run's manifest calls
    failed, is a ``failed`` row, as a reload lists it, here and in ``diff``,
    the export and the MCP server's ``get_failures``. Its swept values are
    its Hydra snapshot's (its ``.hydra/config.yaml``, where a swept dict is
    merged into its key's default, whose interpolations are resolved, as a
    reload reads them, and the config-group choices in its ``hydra.yaml``),
    or, when those do not give the cell the manifest names (a swept value
    written as an interpolation, or a swept dict whose default reads
    ``${hydra:...}``, which resolves only in its job), the text of the
    manifest's key for it, so they are strings; either way in the grid's
    order. Only its snapshot's own overrides (``overrides.yaml``,
    else ``hydra.overrides.task`` in ``hydra.yaml``) say which cell such a
    dir ran: one whose snapshot cannot say names no cell, has no row, and
    a warning names it, as a reload counts its cell not run. The manifest is the run's word when it names the run the
    dir's snapshot names (by age only when either names none, from before
    runs were named). A dir with no record beside a snapshot that names a
    run, and that no manifest calls failed, is a cell whose job died before
    its first record: it has no row, and a reload counts it not run.
    ``finished`` says whether the run ended and wrote its manifest.
    A directory whose ``multirun.yaml`` names no run
    (missing, or from before runs were named) prints no progress line; a
    sweep from before runs were named lists the cells its manifest lists,
    and one from before cell records lists each cell as its manifest gives
    it (its status, and a completed cell's metrics file), as a reload does.
    A ``multirun.yaml`` that cannot be read is warned about, and names no
    run.

    A completed cell whose metrics file is not the one its record wrote (a
    write cut short, a file rewritten since) has no result: its row says
    ``failed``, with no metrics, and a warning names the cell and why, as a
    reload, the MCP server and a resume take it. Beside a record that says
    its task returned None (it wrote no metrics file; a record of 0.21.0 or
    earlier excepted, #374), such a file is ignored: the row says
    ``completed``, with no metrics, and a warning says so. And when a resume
    set aside
    completed results that no cell dir records completed (under
    ``root/.mushin/``: a cell whose job ended before it started, recorded
    failed under ``on_error="nan"``, or one a narrower grid left out whose
    dir another cell took), a last line gives their count and where they
    are: a later resume reuses each whose config and code match, so a cell
    listed ``failed`` may still have its earlier result there.

    Parameters
    ----------
    root :
        A sweep ``working_dir`` (the parent of the numeric per-cell job dirs).
    metrics : list[str] | None
        Restrict the metric columns to these names, in this order (default:
        every metric found, discovery order). An unknown name raises
        ``ValueError`` (like ``sort=``); repeats are deduplicated.
    sort : str | None
        Column to sort rows by (a swept param, ``"status"``, ``"run"`` when
        the table has it, a job column, or a metric). Defaults to the swept
        params' values, ascending (numbers in numeric order), the first
        swept param first. ``"status"`` is always the cell status: a
        swept param named ``status`` is shown (and sorted) as
        ``"status (param)"``, and a metric that shares a swept param's name,
        or ``status``, as ``"<name> (metric)"``.
    jobs : bool
        Add the columns ``job`` (the submitit job id), ``host`` (the node
        the job ran on) and ``logs`` (the folder of its logs) after
        ``status``, from the job a cell's record names; a ``queued`` row
        has only its ``job``, and a cell not run by a submitit launcher has
        none. A swept param or a metric of one of these names is then
        ``"<name> (param)"`` or ``"<name> (metric)"``.

    Returns
    -------
    ShowResult
        ``.rows`` (one dict per row of the table), ``.table`` (the rendered
        string) and ``.progress`` (the latest run's `SweepProgress`, or
        None); the table and the progress line are also printed.
        ``.progress`` holds
        ``run_id``, ``started`` (UTC), ``cells`` (the grid's, None when
        unknown), the run's ``completed``, ``failed``, ``skipped``,
        ``running`` and ``queued`` cells, ``earlier`` (rows other runs
        wrote), ``finished``, and ``done`` and ``not_started``.
    """
    records: list[dict] = []
    root = Path(root)
    # Read once, for the rows and the progress line alike.
    latest = _latest_run(root, stacklevel=3) if root.is_dir() else _Latest()
    lost: list[str] = []
    cells, _ = _scan(root, records=records, latest=latest, lost=lost)
    queued, replaced = _queued(root, cells, records)
    cells = [c for i, c in enumerate(cells) if i not in replaced] + queued
    _warn_sending(root)
    progress = _progress(root, cells, latest, lost)
    # A row another run wrote (`SweepProgress.earlier`: an earlier run's
    # record in a dir of this run, or a queued cell of its launch) looks
    # like this run's but for the run it names: a `run` column says whose
    # each row is. Only then, so the table of a run alone keeps its columns.
    runs = latest.run_id is not None and any(
        c.get("run_id") != latest.run_id for c in cells
    )
    param_cols, columns, rows = _cell_rows(cells, metrics, jobs=jobs, runs=runs)
    if sort is not None:
        if sort not in columns:
            raise ValueError(
                f"sort column {sort!r} not found; available columns: "
                f"{', '.join(columns)}"
            )
        rows.sort(key=lambda r: (r.get(sort) is None, _sortable(r.get(sort))))
    elif param_cols:
        rows.sort(key=lambda r: tuple(_sortable(r.get(p)) for p in param_cols))
    table = _render(columns, rows)
    # The table holds user data (swept values, metric names). A console that
    # cannot encode it gets escapes, laid out again from escaped cells so the
    # columns still line up; one that can gets the table as it is.
    echo(table, relayout=lambda cell: _render(columns, rows, cell))
    if progress is not None:
        echo(str(progress))
    held = _set_aside_line(root) if root.is_dir() else None
    if held is not None:
        echo(held)
    return ShowResult(rows, table, progress)


def _set_aside_line(root: Path) -> str | None:
    """`show`'s line on the completed results a resume set aside in
    ``root`` that no cell dir records completed (`unclaimed_displaced`), or
    None when there is none: without it, a cell can be listed failed (its
    job died before it started, say) while its earlier result, which a
    later resume reuses, sits out of sight under ``.mushin/``."""
    from ._sweep_io import DISPLACED_DIR, unclaimed_displaced

    held = unclaimed_displaced(root)
    n = sum(len(wheres) for wheres in held.values())
    if not n:
        return None
    return (
        f"{n} completed result{'' if n == 1 else 's'} a resume set aside, of "
        f"{len(held)} cell{'' if len(held) == 1 else 's'} no dir records "
        f"completed, {'is' if n == 1 else 'are'} kept in "
        f"{str(root.joinpath(*DISPLACED_DIR))!r}: a later resume reuses "
        "each whose config and code match (delete it while no run is under "
        "way to have those cells computed again)"
    )


def _sortable(v: Any):
    """A total-order key: finite numbers first (numeric order), then everything
    else by string, then NaN last. NaN gets its own bucket so it cannot break the
    sort's total order (``nan < x`` and ``x < nan`` are both False)."""
    if isinstance(v, bool):
        return (1, str(v))
    if isinstance(v, int | float):
        try:
            f = float(v)
        except OverflowError:  # an int beyond float range sorts at that end
            f = math.inf if v > 0 else -math.inf
        if f != f:  # NaN
            return (2, 0.0)
        return (0, f)
    return (1, str(v))


class BestResult:
    """The winner of a sweep (see ``best``).

    Attributes
    ----------
    combo : dict
        The winning cell's swept parameters. With ``best(..., over=...)`` the
        averaged parameters are omitted, so it names a configuration.
    status : str
        The cell's status, always ``"completed"``.
    metrics : dict
        Every metric of the cell. With ``over=`` the mean of every metric that
        is a finite scalar in each cell of the group; the others are omitted.
    value : float
        The optimized metric (its mean over the group with ``over=``).
    dir : Path | None
        The cell's job dir, for locating checkpoints and artifacts. ``None``
        with ``over=``, since the winner is then a group of cells.
    dirs : list[Path]
        The job dirs of every cell behind the result (``[dir]`` for a single
        cell), in job order.
    n : int
        How many cells the result averages; 1 without ``over=``.
    """

    def __init__(
        self,
        combo: dict,
        status: str,
        metrics: dict,
        value: float,
        dir: Path | None,
        *,
        dirs: list[Path] | None = None,
    ):
        self.combo = combo
        self.status = status
        self.metrics = metrics
        self.value = value
        self.dir = dir
        # ``dir is None`` means "a group", which must say which cells it averages.
        if dirs is None:
            if dir is None:
                raise TypeError("a BestResult without a dir needs dirs")
            dirs = [dir]
        self.dirs = list(dirs)
        self.n = len(self.dirs)

    def __repr__(self) -> str:
        if self.dir is None:
            return (
                f"BestResult(combo={self.combo!r}, value={self.value!r}, "
                f"n={self.n}, dirs={self.dirs!r})"
            )
        return (
            f"BestResult(combo={self.combo!r}, value={self.value!r}, dir={self.dir!r})"
        )


def _scalar(v: Any) -> Any:
    """A one-value list or tuple as its value, anything else as it is: a
    per-epoch series of one epoch (a one-epoch fit's `MetricsCallback`
    series) is the scalar ``show``, the export and the dataset read it as,
    so ``best`` and ``diff`` read it so too."""
    if isinstance(v, list | tuple) and len(v) == 1:
        return v[0]
    return v


def _finite_number(v: Any) -> bool:
    """Whether ``v`` is a finite number, a one-value list of one included
    (`_scalar`, whose value the caller then reads)."""
    v = _scalar(v)
    # isfinite, not just `v == v`: an inf metric must not be "best", and a group
    # holding +inf and -inf would make fmean raise instead of being incomplete.
    if isinstance(v, bool) or not isinstance(v, int | float):
        return False
    try:
        return math.isfinite(v)
    except OverflowError:  # an int beyond float range (JSON allows it): no float
        return False


def _is_candidate(cell: dict, metric: str) -> bool:
    return cell["status"] == "completed" and _finite_number(cell["metrics"].get(metric))


def _over_names(over) -> list[str]:
    """The ``over`` argument of ``best`` as a list of distinct names, in the
    caller's order. Checked before the sweep is read, like ``mode``, so a wrong
    argument is not masked by a sweep that has no finite metric yet."""
    if isinstance(over, str):
        names = [over]
    elif isinstance(over, Sequence):  # not a dict or set: their order is not ours
        names = list(over)
    else:
        names = []
    if not names or not all(isinstance(n, str) for n in names):
        raise ValueError(
            f"`over` must be a swept-param name or a sequence of them, got {over!r}"
        )
    return list(dict.fromkeys(names))


def _check_swept(over: list[str], cells: list[dict]) -> None:
    """A name no cell sweeps raises: a typo would otherwise silently average
    over nothing and return the best single cell."""
    swept = _ordered_union([c["combo"] for c in cells])
    unknown = [n for n in over if n not in swept]
    if unknown and cells:  # no cell yet: the "no completed cell" error says so
        raise ValueError(
            f"`over` names {', '.join(map(repr, unknown))}, which the sweep does "
            f"not vary; swept params: {', '.join(swept) or '(none)'}"
        )


def _mean(values: list[float]) -> float | None:
    """``fmean``, or None when it has no finite answer: fsum raises on
    intermediate overflow (two values near 1e308), and a mean of ``inf`` is no
    mean to compare."""
    from statistics import fmean  # statistics costs `import mushin` about 4 ms

    try:
        m = fmean(values)
    except OverflowError:
        return None
    return m if math.isfinite(m) else None


def _best_group(
    cells: list[dict],
    manifest_mtime: float,
    metric: str,
    mode: str,
    over: list[str],
    queued: int = 0,
) -> BestResult:
    """``best(over=...)``: group cells by their combo minus ``over``, average
    ``metric`` within each group and pick the best mean.

    Means are comparable only over the same seeds, so a group counts only when
    it is complete: it has a result (a completed cell with a finite ``metric``)
    at every ``over`` value where any group has one, and one result per value.
    That bar, rather than "every cell present completed", is what makes the
    rule hold: a cell that has not started has no job dir at all, so a
    configuration still missing seeds would otherwise pass mid-sweep, or after
    a kill, and could win on one lucky seed. And rather than "every value any
    cell has", so that a seed that failed for every configuration drops out
    instead of making the sweep unanswerable. While the sweep is unfinished
    (a cell running, ``queued`` cells, a sidecar newer than the manifest that
    ``run()`` writes last, a cell recorded as skipped, or no usable manifest)
    the bar is provisional and the result says so. A single value of ``over`` means
    there is nothing to average, and raises. Skipped groups, and cells whose combo lacks an
    ``over`` param (another grid in flight in a reused ``working_dir``), are
    reported with a warning; no complete group raises."""
    from ._sweep_io import combo_key

    def over_key(c: dict) -> str:
        return combo_key({k: c["combo"][k] for k in over})

    lacking = 0
    groups: dict[str, list[dict]] = {}
    for c in cells:
        if any(k not in c["combo"] for k in over):
            lacking += 1
            continue
        key = combo_key({k: v for k, v in c["combo"].items() if k not in over})
        groups.setdefault(key, []).append(c)
    grouped = [c for g in groups.values() for c in g]

    results = {
        key: [c for c in g if _is_candidate(c, metric)] for key, g in groups.items()
    }
    bar = {over_key(c) for rs in results.values() for c in rs}
    # No bar (no grouped cell has a result) means no complete group, not every
    # group complete over nothing.
    complete = [
        rs
        for rs in results.values()
        if bar and len(rs) == len(bar) and {over_key(c) for c in rs} == bar
    ]
    # A mean that overflows is no mean to compare: the group is skipped too.
    scored = [
        (m, rs)
        for rs in complete
        if (m := _mean([_scalar(c["metrics"][metric]) for c in rs])) is not None
    ]

    names = ", ".join(map(repr, over))
    notes = []
    # Unfinished: a grouped cell still running (a resume re-runs cells under the
    # prior run's manifest), a status sidecar newer than the manifest (a re-run
    # of the same grid overwrites cells in place, and run() writes the manifest
    # last), or no usable manifest (never written, corrupt, or a sweep that
    # predates it).
    in_flight = sum(c["status"] in ("running", "pending") for c in grouped)
    not_run = sum(c["status"] == "skipped" for c in grouped)

    # Cells the run left out (`sample=`, a budget) leave the bar short too,
    # in a sweep that has finished: said apart from an unfinished one.
    left_out = (
        f"{not_run} cell(s) recorded as skipped were left out of the run "
        "(sample=, or a budget ran out), which resume=True would run"
        if not_run
        else None
    )
    if in_flight or queued:
        counts = []
        if in_flight:
            counts.append(
                f"{in_flight} cell(s) recorded as running or without a status"
            )
        if queued:
            counts.append(f"{queued} cell(s) queued")
        why = (
            f"{' and '.join(counts)}; a killed sweep leaves them so, and "
            "resume=True reruns them"
        )
    elif not manifest_mtime:
        why = "no usable manifest: it is written when run() ends, or predates it"
    elif any(c["status_mtime"] > manifest_mtime for c in grouped):
        why = (
            "cells recorded later than the manifest, as when a re-run of the grid "
            "is in flight (or the clocks that wrote them differ)"
        )
    else:
        why = None
    if why:
        notes.append(
            f"the sweep has not finished ({why}), so the bar is the values of "
            f"{names} reached so far, and a configuration whose other cells have "
            "not started looks complete"
        )
    if left_out:
        notes.append(
            f"{left_out}, so the bar is the values of {names} that ran, and a "
            "configuration whose other cells were left out looks complete"
        )
    if len(bar) == 1:  # an empty bar is "no complete group", below
        raise ValueError(
            f"only one value of {names} has a result anywhere (the sweep has one, "
            f"the others failed or were skipped everywhere"
            f"{', or it has not finished: ' + why if why else ''}"
            f"{'; ' + left_out if left_out else ''}), so there is "
            f"nothing to average; `best()` without `over=` returns the best "
            f"single cell."
        )
    dropped = {over_key(c) for c in grouped} - bar
    if dropped:
        notes.append(
            f"{len(dropped)} value(s) of {names} have no result in any group and "
            f"are left out of every mean"
        )
    skipped = len(groups) - len(scored)
    if skipped:
        notes.append(
            f"skipped {skipped} of {len(groups)} groups that lack a result (a "
            f"completed cell with a finite {metric!r}) at a value of {names} where "
            f"another group has one, hold two cells at one value, or whose mean "
            f"overflows"
        )
    if lacking:
        notes.append(
            f"{lacking} cell(s) whose params do not include {names} were left out "
            f"(if they are the sweep you meant, it does not vary {names})"
        )
    if not scored:
        raise ValueError(
            f"no group of cells that share their params other than {names} is "
            f"complete, so no mean is comparable: {'; '.join(notes)}. `best()` "
            f"without `over=` still returns the best single cell."
        )
    if notes:
        warnings.warn(
            f"best(over={over!r}): {'; '.join(notes)}; the result compares the "
            f"{len(scored)} complete group(s).",
            UserWarning,
            stacklevel=3,
        )

    value, pick = (max if mode == "max" else min)(scored, key=lambda t: t[0])
    means = {}
    for m in _ordered_union([c["metrics"] for c in pick]):
        if all(_finite_number(c["metrics"].get(m)) for c in pick):
            mean = _mean([_scalar(c["metrics"][m]) for c in pick])
            if mean is not None:
                means[m] = mean
    return BestResult(
        combo={k: v for k, v in pick[0]["combo"].items() if k not in over},
        status="completed",
        metrics=means,
        value=value,
        dir=None,
        dirs=[c["dir"] for c in pick],
    )


def best(
    root,
    metric: str,
    *,
    mode: str = "max",
    over: str | Sequence[str] | None = None,
) -> BestResult:
    """Return the completed cell that optimizes ``metric`` across the sweep, or,
    with ``over=``, the configuration whose mean ``metric`` over the named
    swept params is best.

    The cells are the latest run's, the ones ``show`` lists as its own: a
    record another run wrote in one of its dirs (a late job of an earlier
    run, which ``show`` lists as that run's row) is no result of the sweep.

    Parameters
    ----------
    root :
        A sweep ``working_dir``.
    metric :
        The metric to optimize; it must be a finite scalar in each cell.
    mode : str
        ``"max"`` (default) or ``"min"``.
    over : str | Sequence[str] | None
        Swept params to average over, typically ``"seed"``. The default picks
        the single best cell, which is one seed; ``over="seed"`` groups the
        cells that share every other param, averages ``metric`` within each
        group and returns the best group, so a lucky seed cannot win. Means
        are comparable only over the same seeds, so only a complete group
        counts: one with a result (a completed cell with a finite ``metric``)
        at every seed where any group has one. The others (a failed cell, a
        ``sample=`` sweep's holes, a configuration whose seeds have not all
        run) are skipped with a warning; a seed that failed for every
        configuration drops out instead. On a sweep still running the seeds
        reached so far set the bar, and the warning says so; the definitive
        answer comes once the sweep has finished. One value of ``over`` has
        nothing to average, and raises.

    Returns
    -------
    BestResult
        With ``over=``, its ``combo`` omits the averaged params, ``value`` and
        ``metrics`` are means, ``n`` counts the cells, ``dirs`` lists their job
        dirs and ``dir`` is ``None``.

    Raises
    ------
    ValueError
        If ``mode`` is invalid, no completed cell has ``metric`` as a finite
        scalar (the error lists the scalar metrics that are available), ``over``
        is not a swept-param name or a sequence of them, names a param the
        sweep does not vary, no group is complete, or one value of ``over``
        has a result.
    FileNotFoundError
        If ``root`` is not a directory.
    """
    if mode not in ("max", "min"):
        raise ValueError(f"`mode` must be 'max' or 'min', got {mode!r}")
    names = None if over is None else _over_names(over)

    records: list[dict] | None = None if names is None else []
    cells, manifest_mtime = _scan(root, mtimes=names is not None, records=records)
    # The latest run's results: a record another run wrote in one of its
    # dirs (`_scan`) is no result of it, as a reload gives that dir none.
    cells = [c for c in cells if not c["another_run"]]
    if names is not None:
        _check_swept(names, cells)
    candidates = [c for c in cells if _is_candidate(c, metric)]
    if not candidates:
        available = sorted(
            {
                k
                for c in cells
                if c["status"] == "completed"
                for k, v in c["metrics"].items()
                if _finite_number(v)
            }
        )
        raise ValueError(
            f"no completed cell has a finite scalar metric {metric!r}. "
            f"Available scalar metrics: {', '.join(available) or '(none)'}."
        )

    if names is not None:
        # Queued cells say the sweep has not finished; their combos are the
        # overrides' text, for display, so they are counted, not grouped.
        queued, _ = _queued(root, cells, records)
        return _best_group(
            cells, manifest_mtime, metric, mode, names, queued=len(queued)
        )

    pick = (max if mode == "max" else min)(
        candidates, key=lambda c: _scalar(c["metrics"][metric])
    )
    return BestResult(
        combo=dict(pick["combo"]),
        status=pick["status"],
        metrics=dict(pick["metrics"]),
        value=_scalar(pick["metrics"][metric]),
        dir=pick["dir"],
    )


def _render(columns: list[str], rows: list[dict], cell=str) -> str:
    """The table as text. ``cell`` maps each header and formatted value
    before the column widths are measured (``echo`` passes one that escapes
    for the console, when ``show`` or ``diff`` cannot print the table as it
    is)."""
    if not rows:
        return "(no cells found)"
    lines = [[cell(c) for c in columns]]
    lines += [[cell(_fmt(r.get(c))) for c in columns] for r in rows]
    widths = [max(len(text) for text in col) for col in zip(*lines, strict=True)]

    def join(texts) -> str:
        return "  ".join(t.ljust(w) for t, w in zip(texts, widths, strict=True))

    header, *body = lines
    sep = "  ".join("-" * w for w in widths)
    return "\n".join([join(header), sep, *(join(row) for row in body)])


def _read_provenance(cells: list[dict]) -> dict | None:
    """A representative provenance record for a sweep, from the cells a
    view lists (`_read_cells`, in their dirs' order), so an earlier run's
    dir left in a reused ``working_dir`` does not stand for it: the first
    cell's ``mushin_provenance.json`` that has an accelerator, else the
    first, or None if none is readable."""
    from ._provenance import representative_record

    return representative_record(c["dir"] / PROVENANCE_FILE for c in cells)


# Fields that vary per cell / per run rather than describing the environment;
# excluded from the provenance delta so it reports only real env changes.
_PROV_VOLATILE = frozenset({"timestamp", "config"})


def _flatten(d: dict, prefix: str = "") -> dict:
    out: dict[str, Any] = {}
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(_flatten(v, key + "."))
        else:
            out[key] = v
    return out


def _accelerator_unrecorded(record: dict | None) -> bool:
    # A record that is missing altogether reports every field as (None, value),
    # the accelerator among them; the rule is for a record that has none.
    return record is not None and not isinstance(record.get("accelerator"), dict)


def _diff_provenance(a: dict | None, b: dict | None) -> dict:
    """Flattened field-by-field diff of two provenance records, excluding
    volatile fields and an accelerator that either side did not record.
    Returns ``{dotted_key: (a_value, b_value)}`` for every field whose value
    differs (a field present on only one side reads as ``None`` on the
    other)."""
    skip = set(_PROV_VOLATILE)
    # A null accelerator means "not recorded": the cell's process never
    # imported torch, so a torch sweep against a scikit-learn sweep on the same
    # box is no hardware change. A dict is recorded whenever torch was loaded
    # (its cuda is the wheel's build, its cudnn and device None until the
    # task initialized CUDA) and still compares, so a CPU-only torch build
    # against a GPU box is reported, as it always was.
    if _accelerator_unrecorded(a) or _accelerator_unrecorded(b):
        skip.add("accelerator")
    fa = _flatten({k: v for k, v in (a or {}).items() if k not in skip})
    fb = _flatten({k: v for k, v in (b or {}).items() if k not in skip})
    changed = {}
    for k in sorted(set(fa) | set(fb)):
        va, vb = fa.get(k), fb.get(k)
        if va != vb:
            changed[k] = (va, vb)
    return changed


class DiffResult:
    """The result of ``diff``: ``rows`` (one per shared cell, each with its
    swept params and a ``deltas`` map of ``metric -> (a, b, b - a)``; a param
    named ``deltas`` is ``"deltas (param)"``), ``only_in_a`` / ``only_in_b``
    (combos unique to each sweep, with the params' own names), the
    ``provenance`` delta, and the rendered ``table``. ``str()`` returns the
    table."""

    def __init__(self, rows, only_in_a, only_in_b, provenance, table):
        self.rows = rows
        self.only_in_a = only_in_a
        self.only_in_b = only_in_b
        self.provenance = provenance
        self.table = table

    def __str__(self) -> str:
        return self.table

    def __repr__(self) -> str:
        return self.table


def _combo_order(combo: dict) -> tuple:
    """A combo's place in a listing of combos: its values in order, each by
    `_sortable` (numbers in numeric order, so seed 10 after seed 2), as
    ``show`` and the export sort rows."""
    return tuple(_sortable(v) for v in combo.values())


def _cell_order(cell: dict) -> tuple:
    """A cell's place in `diff`'s listing: by its combo (`_combo_order`, then
    its key), then, for two cells of one combo, by job number."""
    from ._sweep_io import combo_key

    num = cell.get("job_num")
    known = isinstance(num, int) and not isinstance(num, bool)
    return (
        _combo_order(cell["combo"]),
        combo_key(cell["combo"]),
        (not known, num if known else 0),
    )


def _element(cell: dict, latest: _Latest, grid: dict | None) -> tuple | None:
    """Which element of each axis of its sweep's grid ``cell`` ran: each
    swept name with the text its sweeper wrote for that element
    (``grid``, `_grid_texts`), as its job's own overrides name it
    (`workflows._grid_elements`, the rule a reload keys a dir by): its
    record's, else, for a record from before it held them, its dir's Hydra
    snapshot's (`job_override_texts`), where ``latest`` (its sweep's
    `_latest_run`) says the jobs keep one. None where neither says, or
    names no one element of each axis, or the sweep's multirun.yaml names
    no grid."""
    from ._sweep_io import job_override_texts
    from .workflows import _grid_elements

    if grid is None:
        return None
    own = cell.get("overrides")
    if own is None and cell.get("dir") is not None and latest.output_subdir:
        own, _ = job_override_texts(
            snapshot_path(cell["dir"], output_subdir=latest.output_subdir)
        )
    if own is None:
        return None
    names = sorted(cell["combo"])
    elements = _grid_elements(own, grid, names)
    if elements is None:
        return None
    return tuple((n, grid[n][elements[n]].partition("=")[2]) for n in names)


def _pairs(
    cells_a: list[dict], side_a: tuple, cells_b: list[dict], side_b: tuple
) -> tuple[list[tuple[dict, dict]], list[dict], list[dict], list[str]]:
    """`diff`'s cells of sweep a paired with those of sweep b:
    ``(pairs, only_a, only_b, unpaired)``, each list in `_cell_order`.

    A cell pairs with the cell of the other sweep that holds its combo.
    Two cells of one sweep can hold one combo (two elements of an
    interpolated axis whose values resolve alike, ``${base}`` and 0.1,
    which `show`, the export and the dataset keep apart, #386): such cells
    pair by the element of the grid each ran (`_element`; ``side_a`` and
    ``side_b`` are each sweep's ``(_latest_run, _grid_texts)``), as the two
    datasets' coordinates
    align them, and one that no cell of the other sweep ran the element of
    is of its sweep only. Keyed by combo alone, the later cell took the
    earlier's place, and its comparison was dropped with no word. Where
    a cell of such a combo does not say its element, none of the combo's
    cells is paired: each is of its sweep only, and the combo's key is in
    ``unpaired``, for `diff` to say so."""
    from ._sweep_io import combo_key

    by_a: dict[str, list[dict]] = {}
    by_b: dict[str, list[dict]] = {}
    for cells, by in ((cells_a, by_a), (cells_b, by_b)):
        for c in cells:
            by.setdefault(combo_key(c["combo"]), []).append(c)
    pairs: list[tuple[dict, dict]] = []
    only_a: list[dict] = []
    only_b: list[dict] = []
    unpaired: list[str] = []
    for key in sorted(by_a.keys() | by_b.keys()):
        held_a, held_b = by_a.get(key, []), by_b.get(key, [])
        if len(held_a) == 1 and len(held_b) == 1:
            pairs.append((held_a[0], held_b[0]))
            continue
        if not held_a or not held_b:
            only_a += held_a
            only_b += held_b
            continue
        named_a = [_element(c, *side_a) for c in held_a]
        named_b = [_element(c, *side_b) for c in held_b]
        if None in named_a + named_b or (
            len(set(named_a)) < len(named_a) or len(set(named_b)) < len(named_b)
        ):
            only_a += held_a
            only_b += held_b
            unpaired.append(key)
            continue
        in_b = dict(zip(named_b, held_b, strict=True))
        for element, c in zip(named_a, held_a, strict=True):
            if element in in_b:
                pairs.append((c, in_b.pop(element)))
            else:
                only_a.append(c)
        only_b += in_b.values()
    pairs.sort(key=lambda pair: _cell_order(pair[0]))
    only_a.sort(key=_cell_order)
    only_b.sort(key=_cell_order)
    return pairs, only_a, only_b, unpaired


def diff(a, b, *, metrics: list[str] | None = None) -> DiffResult:
    """Compare two sweep directories ``a`` and ``b``.

    Each sweep's cells are its latest run's, as ``best`` reads them (not a
    row ``show`` lists as another run's). Cells are aligned by their
    swept-param combination; two cells of one sweep that hold one
    combination (two values of an interpolated axis that resolve alike,
    ``${base}`` and 0.1), by the value of the grid each ran, as the two
    datasets align them. A cell no cell of the other sweep aligns with is
    of its sweep only, and where two such cells do not say which value they
    ran (a record from before mushin kept its job's overrides, beside no
    Hydra snapshot), neither is aligned, with a warning naming the
    combination. For each shared cell
    the delta ``b - a`` is
    computed for every metric that is a finite scalar in both, and only
    when the cell is ``completed`` on BOTH sides (a failed/skipped cell may
    carry a stale sidecar from a prior attempt; its row appears with empty
    ``deltas``). Cells present in only one sweep are reported separately,
    along with a diff of the two runs' environment provenance
    (git/packages/python, and the accelerator when both runs recorded one).
    Rows and the cells of one sweep only are in ``show``'s order: by their
    swept params' values, numbers in numeric order.

    Parameters
    ----------
    a, b :
        Two sweep directories (each a ``working_dir``); each delta is
        ``b - a``.
    metrics : list[str] | None
        The metrics to compare, in this order (default: every metric of a
        cell of ``a``, in its order); repeats are deduplicated. A name that
        is no metric of either sweep raises ``ValueError``, as in ``show``.

    Returns
    -------
    DiffResult
        ``.rows`` (one per shared cell: its swept params and a ``deltas`` dict
        of ``(a, b, b - a)`` per metric; a swept param named ``deltas`` is
        ``"deltas (param)"``), ``.only_in_a`` / ``.only_in_b`` (the combos of
        the cells of one sweep only, one per cell), ``.provenance``
        (``{field: (a, b)}``), and ``.table``; the table prints.

    Raises
    ------
    FileNotFoundError
        If ``a`` or ``b`` is not a directory.
    ValueError
        If ``metrics`` names a metric of neither sweep.
    """
    # Each sweep's cells as `_read_cells` gives them, and the text its
    # sweeper wrote for each element of its grid, by which two cells of one
    # combo pair (`_pairs`).
    read: list[list[dict]] = []
    sides = []
    for root in (Path(a), Path(b)):
        latest = _latest_run(root, stacklevel=3) if root.is_dir() else _Latest()
        cells, _ = _scan(root, latest=latest, stacklevel=3)
        read.append([c for c in cells if not c["another_run"]])
        sides.append((latest, _grid_texts(latest.cfg)))
    read_a, read_b = read
    # Checked as `show` checks it: a typo silently comparing nothing (every
    # row with no deltas) is worse than an error.
    want = None
    if metrics is not None:
        want = _apply_metric_filter(
            metrics, _ordered_union([c["metrics"] for c in (*read_a, *read_b)])
        )
    pairs, alone_a, alone_b, unpaired = _pairs(read_a, sides[0], read_b, sides[1])
    if unpaired:
        from ._console import warn_best_effort

        warn_best_effort(
            f"diff: {len(unpaired)} combination(s) are held by more than one cell "
            "of a sweep (two values of an interpolated axis that resolve alike), "
            "and a cell of each does not say which value of the grid it ran (its "
            "record is from before mushin kept its job's overrides, and its Hydra "
            "snapshot is lost): "
            + "; ".join(repr(key) for key in unpaired[:5])
            + (" ..." if len(unpaired) > 5 else "")
            + ". Their cells are not aligned: each is listed as of its sweep only.",
            stacklevel=2,
        )
    only_in_a = [dict(c["combo"]) for c in alone_a]
    only_in_b = [dict(c["combo"]) for c in alone_b]

    rows = []
    for ca, cb in pairs:
        deltas: dict[str, tuple] = {}
        # Deltas only between COMPLETED cells: a failed/skipped cell may still
        # carry a stale metrics sidecar from a prior attempt, and a Δ computed
        # from it would present the failure as an unchanged result.
        both_completed = ca["status"] == "completed" and cb["status"] == "completed"
        names = list(ca["metrics"]) if want is None else want
        for name in names if both_completed else ():
            ra, rb = ca["metrics"].get(name), cb["metrics"].get(name)
            # `_finite_number` unwraps a one-value list itself, so it is
            # given the values as read: unwrapped first, a nested one
            # (``[[1.0]]``) would pass as a number and fail the subtraction,
            # where `best` and `show` leave it out as no scalar.
            if _finite_number(ra) and _finite_number(rb):
                va, vb = _scalar(ra), _scalar(rb)
                deltas[name] = (va, vb, vb - va)
        # A swept param named ``deltas`` would be overwritten by the deltas.
        row: dict[str, Any] = {
            _free_name(p, {"deltas"}, "(param)"): v for p, v in ca["combo"].items()
        }
        row["deltas"] = deltas
        rows.append(row)

    provenance = _diff_provenance(_read_provenance(read_a), _read_provenance(read_b))
    table = _render_diff(rows, only_in_a, only_in_b, provenance)
    # User data, laid out for the console as in show().
    echo(
        table,
        relayout=lambda cell: _render_diff(
            rows, only_in_a, only_in_b, provenance, cell
        ),
    )
    return DiffResult(rows, only_in_a, only_in_b, provenance, table)


def _render_diff(rows, only_in_a, only_in_b, provenance, cell=str) -> str:
    param_cols = _ordered_union(
        [{k: v for k, v in r.items() if k != "deltas"} for r in rows]
    )
    metric_cols = _ordered_union([r["deltas"] for r in rows])
    # "(b-a)" rather than a Greek delta: cp1252 and cp437, the code pages of a
    # Western Windows pipe and console, have no capital delta, and the header
    # also says which way the subtraction goes. No space, so a header splits
    # on whitespace into one token per column, as the Greek-delta one did.
    delta = {m: f"{m}(b-a)" for m in metric_cols}
    columns = [*param_cols, *delta.values()]
    flat_rows = []
    for r in rows:
        fr = {p: r.get(p) for p in param_cols}
        for m in metric_cols:
            fr[delta[m]] = r["deltas"][m][2] if m in r["deltas"] else None
        flat_rows.append(fr)
    parts = [_render(columns, flat_rows, cell) if rows else "(no shared cells)"]
    if only_in_a:
        parts.append(f"only in a ({len(only_in_a)}): {only_in_a}")
    if only_in_b:
        parts.append(f"only in b ({len(only_in_b)}): {only_in_b}")
    if provenance:
        parts.append("provenance changes:")
        parts.extend(f"  {k}: {va!r} -> {vb!r}" for k, (va, vb) in provenance.items())
    return "\n".join(parts)
