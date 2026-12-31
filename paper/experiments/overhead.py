# Copyright 2023, MASSACHUSETTS INSTITUTE OF TECHNOLOGY
# SPDX-License-Identifier: MIT
"""What a sweep costs beyond its task: seconds per cell of a task that does
nothing, under a plain loop, in the tools of Section 5 that are closest to
mushin and save every cell to disk, under Hydra's own multirun and in mushin.

Each measurement runs in a fresh process, and times the call alone, not the
imports. mushin's second time is a resume of the finished sweep, whose cells
all return their saved results.

    python overhead.py
"""

from __future__ import annotations

import json
import statistics
import subprocess
import sys
import tempfile
from importlib.metadata import version
from pathlib import Path

from common import save

SIZES = (10, 50, 200, 500)
REPEATS = 5

LOOP = """
import json, sys, time
def task(x): return dict(y=float(x))
n = int(sys.argv[1])
t = time.perf_counter()
rows = [task(x) for x in range(n)]
print(json.dumps([time.perf_counter() - t]))
"""

JOBLIB = """
import json, sys, time
from joblib import Memory
def task(x): return dict(y=float(x))
n = int(sys.argv[1])
t = time.perf_counter()
cached = Memory(sys.argv[2], verbose=0).cache(task)
rows = [cached(x) for x in range(n)]
print(json.dumps([time.perf_counter() - t]))
"""

PIPEFUNC = """
import json, sys, time
from pipefunc import PipeFunc, Pipeline
def task(x): return float(x)
if __name__ == "__main__":
    n = int(sys.argv[1])
    t = time.perf_counter()
    cached = PipeFunc(task, "y", mapspec="x[x] -> y[x]", cache=True)
    study = Pipeline([cached], cache_type="disk", cache_kwargs={"cache_dir": sys.argv[2]})
    ds = study.map({"x": list(range(n))}, parallel=False).to_xarray()
    print(json.dumps([time.perf_counter() - t]))
    assert [float(y) for y in ds["y"].values] == [float(x) for x in range(n)]
"""

XYZPY = """
import json, sys, time
import xyzpy
def task(x): return float(x)
if __name__ == "__main__":
    n = int(sys.argv[1])
    t = time.perf_counter()
    ds = xyzpy.cultivate(
        task, var_names="y", data_name=sys.argv[2] + ".h5", combos=dict(x=list(range(n))),
        raise_errors=False, on_existing="reap", on_error="raise", verbosity=0,
    )
    print(json.dumps([time.perf_counter() - t]))
    assert ds["y"].values.tolist() == [float(x) for x in range(n)]
"""

HYDRA = """
import json, sys, time
import hydra
from omegaconf import OmegaConf
from hydra.core.config_store import ConfigStore
ConfigStore.instance().store(name="config", node={"x": 0})
@hydra.main(version_base="1.3", config_path=None, config_name="config")
def task(cfg): return dict(y=float(cfg.x))
n = int(sys.argv[1])
sys.argv = ["app", "--multirun", "x=" + ",".join(map(str, range(n))),
            "hydra.sweep.dir=" + sys.argv[2]]
t = time.perf_counter()
task()
print(json.dumps([time.perf_counter() - t]))
"""

MUSHIN = """
import json, sys, time
import mushin
@mushin.sweep
def task(x): return dict(y=float(x))
if __name__ == "__main__":
    n = int(sys.argv[1])
    grid = dict(x=mushin.multirun(list(range(n))), working_dir=sys.argv[2])
    times = []
    for resume in (False, True):
        t = time.perf_counter()
        ds = task.run(**grid, resume=resume)
        times.append(time.perf_counter() - t)
        assert ds["y"].values.tolist() == [float(x) for x in range(n)]
    print(json.dumps(times))
"""


#: What is timed once; mushin's script times a first run and a resume.
ONCE = {
    "loop": LOOP,
    "joblib": JOBLIB,
    "pipefunc": PIPEFUNC,
    "xyzpy": XYZPY,
    "hydra": HYDRA,
}


def measure(source: str, n: int) -> list[float]:
    with tempfile.TemporaryDirectory() as tmp:
        script = Path(tmp) / "script.py"
        script.write_text(source, encoding="utf-8")
        done = subprocess.run(
            [sys.executable, str(script), str(n), str(Path(tmp) / "sweep")],
            cwd=tmp,
            capture_output=True,
            text=True,
            check=True,
        )
    return json.loads(done.stdout.strip().splitlines()[-1])


def main() -> None:
    rows = []
    for n in SIZES:
        # Interleaved, so a slow spell of the machine is spread over all.
        runs = {name: [] for name in (*ONCE, "mushin", "resume")}
        for _ in range(REPEATS):
            for name, source in ONCE.items():
                runs[name] += measure(source, n)
            first, again = measure(MUSHIN, n)
            runs["mushin"].append(first)
            runs["resume"].append(again)
        row = {"cells": n}
        for name, times in runs.items():
            row[name] = {
                "seconds": times,
                "ms_per_cell": 1000 * statistics.median(times) / n,
            }
        rows.append(row)
        print(n, {k: round(row[k]["ms_per_cell"], 2) for k in runs})
    others = {name: version(name) for name in ("joblib", "pipefunc", "xyzpy")}
    save("overhead", {"repeats": REPEATS, "others": others, "rows": rows})


if __name__ == "__main__":
    main()
