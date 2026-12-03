# Copyright 2023, MASSACHUSETTS INSTITUTE OF TECHNOLOGY
# SPDX-License-Identifier: MIT
"""What mushin got from hydra-zen's import-time patches, checked in a
process that imports only mushin.

``import hydra_zen`` patches Hydra and OmegaConf for the whole process, and
mushin relies on two of the patches: with OmegaConf 2.3, OmegaConf's YAML
loader learns the tags Python 3.13 gives ``pathlib.Path``
(``pathlib._local.PosixPath``); on Python 3.14 and later
with hydra-core 1.3, a ``hydra.main`` app builds its argument parser past
argparse's new help-string check. mushin had both through its import of
hydra_zen; it no longer imports hydra_zen, and applies each itself where it
needs it (``mushin._hydra.patch_yaml_loader_for_paths``,
``patch_hydra_main_parser``). Each test runs in a child process that imports
mushin and nothing else, and checks that hydra_zen stayed out of it: in this
process the test modules that import hydra_zen would apply the patches.
"""

from __future__ import annotations

import subprocess
import sys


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
import sys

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
assert "hydra_zen" not in sys.modules
"""


def test_a_sweep_over_a_config_holding_a_path_runs_and_reloads(tmp_path):
    """The sweep's YAML files hold a ``pathlib.Path``, which OmegaConf
    writes with the class's module in its tag: ``pathlib._local.PosixPath``
    on Python 3.13 (3.14 moved it back to ``pathlib``), which OmegaConf 2.3
    cannot read back unpatched (2.4 reads it itself). run() reads its
    multirun.yaml back; so do ``load_from_dir`` and ``show``."""
    _run(["-c", _PATH_SWEEP], cwd=tmp_path)


def test_the_ddp_child_entry_point_builds_its_parser(tmp_path):
    """HydraDDP starts each rank past the first as ``python -P -c <prelude>
    -cp <job>/.hydra -cn config.yaml``, whose prelude runs
    ``mushin.lightning._pl_main``, a ``hydra.main`` app, by name. On Python 3.14 and later, hydra-core 1.3's argument
    parser fails argparse's help-string check (``ValueError: badly formed
    help string``) unless patched; hydra-core 1.4's passes it. ``--help``
    builds the parser and composes the config, and trains nothing. (Without
    a config to compose, ``--help`` fails on every Python.)"""
    import pytorch_lightning  # noqa: F401 - declared: must import, not skip

    from mushin.lightning import launchers

    (tmp_path / "config.yaml").write_text("{}\n")
    _run(
        [
            *("-P", "-c", launchers._CHILD_PRELUDE),
            *("-cp", str(tmp_path), "-cn", "config.yaml", "--help"),
        ],
        cwd=tmp_path,
    )


def test_the_ddp_child_entry_point_imports_no_hydra_zen(tmp_path):
    """What the child imports before Hydra runs: mushin's own ``zen`` and
    patches, not hydra-zen's."""
    import pytorch_lightning  # noqa: F401 - declared: must import, not skip

    _run(
        [
            "-c",
            "import sys, mushin.lightning._pl_main; "
            "assert 'hydra_zen' not in sys.modules",
        ],
        cwd=tmp_path,
    )


def test_the_parser_patch_turns_the_check_off_while_hydra_builds(monkeypatch):
    """The patch's mechanics, on any Python and Hydra (the child process
    above exercises it only on Python 3.14 with hydra-core 1.3): Hydra's
    parser is built with argparse's help check off, by both names Hydra
    calls it by, and the check is back afterwards."""
    import argparse

    import hydra  # noqa: F401 - loads the `hydra.main` module
    from hydra._internal import utils as hydra_utils

    from mushin import _hydra

    # The module; `hydra.main` on the package is the decorator.
    main_module = sys.modules["hydra.main"]

    sentinel = object()
    monkeypatch.setattr(argparse.ArgumentParser, "_check_help", sentinel, raising=False)
    seen = []
    monkeypatch.setattr(
        hydra_utils,
        "get_args_parser",
        lambda: seen.append(argparse.ArgumentParser._check_help) or "parser",
    )
    monkeypatch.setattr(main_module, "get_args_parser", None)
    monkeypatch.setattr(sys, "version_info", (3, 14, 0))
    monkeypatch.setattr(_hydra, "hydra_at_least_14", lambda: False)
    _hydra.patch_hydra_main_parser.__wrapped__()
    assert main_module.get_args_parser is hydra_utils.get_args_parser
    assert hydra_utils.get_args_parser() == "parser"
    assert seen and seen[0] is not sentinel  # off while Hydra builds
    assert argparse.ArgumentParser._check_help is sentinel  # and back
