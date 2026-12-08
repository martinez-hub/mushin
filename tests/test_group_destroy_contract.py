# Copyright 2023, MASSACHUSETTS INSTITUTE OF TECHNOLOGY
# SPDX-License-Identifier: MIT
"""What mushin's torch floor rests on: a rank that destroys its process
group before it exits, or from an `atexit` hook as it exits, exits cleanly
while a thread of the group waits for the GIL
(`mushin.lightning.launchers._destroy_rank_group`, `_destroy_group_at_exit`).

Each test runs tests/_group_exit.py, two ranks over gloo with no mushin,
which forces the timing: rank 1's gloo worker, done with a collective
whose input's Python object C++ owns, waits for the GIL as rank 1 exits.
"""

import re
import subprocess
import sys
from pathlib import Path

import pytest
import torch

SCRIPT = Path(__file__).with_name("_group_exit.py")
TORCH = tuple(int(part) for part in torch.__version__.split("+")[0].split(".")[:2])

pytestmark = pytest.mark.skipif(
    sys.platform != "linux",
    reason="the forced timing and what it does were measured on Linux",
)


def _rank_1_exit(variant: str, folder: Path) -> str:
    done = subprocess.run(
        [sys.executable, str(SCRIPT), variant, str(folder)],
        capture_output=True,
        text=True,
        timeout=180,
    )
    found = re.search(r"^CODE (\S+)$", done.stdout, re.MULTILINE)
    assert found, f"rank 0 said nothing:\n{done.stdout}\n{done.stderr}"
    return found[1]


def test_a_rank_that_destroys_its_group_first_exits_cleanly(tmp_path):
    """The destroy joins the group's threads while the interpreter still
    runs, letting go of the GIL as it waits, so the worker frees the
    object and the rank exits with code 0.

    Before torch 2.8 the destroy held the GIL and deadlocked on the
    worker (rank 1 never exited; measured on 2.4.1, 2.6.0 and 2.7.1),
    which is why mushin requires 2.8."""
    assert _rank_1_exit("destroy", tmp_path) == "0"


def test_a_rank_that_destroys_its_group_from_an_atexit_hook_exits_cleanly(
    tmp_path,
):
    """The same from an `atexit` hook, as an externally launched rank
    destroys its group (`launchers._destroy_group_at_exit`): the interpreter
    runs the hook before it begins to shut down, so the worker gets the GIL
    while it still can free the object."""
    assert _rank_1_exit("atexit", tmp_path) == "0"


@pytest.mark.skipif(
    sys.version_info >= (3, 14) or TORCH >= (2, 14),
    reason=(
        "measured on Python 3.11 to 3.13 with torch 2.8 to 2.13: Python 3.14 "
        "no longer ends a thread that takes the GIL during shutdown, and on "
        "torch 2.15 such a rank exits cleanly"
    ),
)
def test_a_rank_that_keeps_its_group_does_not_exit_cleanly(tmp_path):
    """The other half, which shows the forced timing does what it is for:
    left to the interpreter's shutdown, the worker takes the GIL there,
    and Python ends it inside a C++ destructor, so the rank aborts
    ("terminate called without an active exception", code -6: torch 2.8
    on Python 3.11), or never exits (torch 2.10 to 2.13 on Python 3.13)."""
    assert _rank_1_exit("keep", tmp_path) in {"-6", "HUNG"}
