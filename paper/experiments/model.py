# Copyright 2023, MASSACHUSETTS INSTITUTE OF TECHNOLOGY
# SPDX-License-Identifier: MIT
"""Model-check the launch protocol and keep each configuration's outcome.

Runs `scripts/check_launch_model.py`, which needs Java 11 or later and TLC's
jar, and saves what TLC found: the properties that hold or break, the distinct
states it reached and the seconds it took.

    python model.py tla2tools.jar
"""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

from common import save

ROOT = Path(__file__).resolve().parent.parent.parent
LINE = re.compile(
    r"^ok\s+(\S+)\s+(holds|breaks (\w+)) \((\d+) states, ([\d.]+) s\)$", re.M
)


def main() -> None:
    done = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "check_launch_model.py"),
            "--jar",
            sys.argv[1],
        ],
        capture_output=True,
        text=True,
    )
    print(done.stdout)
    done.check_returncode()
    rows = [
        {
            "name": name.removesuffix(f"-{broken}"),
            "breaks": broken or None,
            "states": int(states),
            "seconds": float(seconds),
        }
        for name, _, broken, states, seconds in LINE.findall(done.stdout)
    ]
    assert len({r["name"] for r in rows}) == int(
        re.search(r"All (\d+) configurations", done.stdout)[1]
    )
    save("model", {"checks": rows})


if __name__ == "__main__":
    main()
