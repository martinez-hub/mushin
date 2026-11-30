# Copyright 2023, MASSACHUSETTS INSTITUTE OF TECHNOLOGY
# SPDX-License-Identifier: MIT
"""What mushin gets from hydra-zen's import-time patches, checked in a
process that imports only mushin.

``import hydra_zen`` patches Hydra and OmegaConf for the whole process, and
mushin relies on two of the patches: on Python 3.13 and later with OmegaConf
2.3, OmegaConf's YAML loader learns the tags Python 3.13 gives
``pathlib.Path`` (``pathlib._local.PosixPath``); on Python 3.14 and later
with hydra-core 1.3, a ``hydra.main`` app builds its argument parser past
argparse's new help-string check. mushin has both today only because it
imports hydra_zen. Each test runs in a child process that imports mushin and
nothing else, so it fails once mushin stops importing hydra_zen without
providing the patch itself. In this process the test modules that import
hydra_zen would apply the patches for it.
"""

from __future__ import annotations

import subprocess
import sys

import pytest


def _run(args: list[str], cwd) -> None:
    done = subprocess.run(
        [sys.executable, *args],
        cwd=cwd,
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert done.returncode == 0, done.stdout + done.stderr


_PATH_SWEEP = """
import dataclasses
import pathlib

import mushin
from mushin import MultiRunMetricsWorkflow, multirun


@dataclasses.dataclass
class Config:
    out: pathlib.Path = pathlib.Path("results")


class Sweep(MultiRunMetricsWorkflow):
    @staticmethod
    def task(seed: int, out: pathlib.Path) -> dict:
        assert isinstance(out, pathlib.Path), type(out)
        return dict(val=float(seed))


Sweep(Config).run(seed=multirun([0, 1]), working_dir="sweep")
loaded = Sweep().load_from_dir("sweep", metrics_filename=None)
assert loaded.to_xarray().sizes == {"seed": 2}, loaded.to_xarray()
rows = mushin.show("sweep").rows
assert [row["status"] for row in rows] == ["completed"] * 2, rows
"""


def test_a_sweep_over_a_config_holding_a_path_runs_and_reloads(tmp_path):
    """The sweep's YAML files hold a ``pathlib.Path``, which OmegaConf
    writes with the class's module in its tag: ``pathlib._local.PosixPath``
    on Python 3.13 and later, which OmegaConf 2.3 cannot read back unpatched
    (2.4 reads it itself). run() reads its multirun.yaml back; so do
    ``load_from_dir`` and ``show``."""
    _run(["-c", _PATH_SWEEP], cwd=tmp_path)


def test_the_ddp_child_entry_point_builds_its_parser(tmp_path):
    """HydraDDP starts each rank past the first as ``python -m
    mushin.lightning._pl_main -cp <job>/.hydra -cn config.yaml``, a
    ``hydra.main`` app. On Python 3.14 and later, hydra-core 1.3's argument
    parser fails argparse's help-string check (``ValueError: badly formed
    help string``) unless patched; hydra-core 1.4's passes it. ``--help``
    builds the parser and composes the config, and trains nothing. (Without
    a config to compose, ``--help`` fails on every Python.)"""
    pytest.importorskip("pytorch_lightning")
    (tmp_path / "config.yaml").write_text("{}\n")
    _run(
        [
            *("-m", "mushin.lightning._pl_main"),
            *("-cp", str(tmp_path), "-cn", "config.yaml", "--help"),
        ],
        cwd=tmp_path,
    )
