# Copyright 2023, MASSACHUSETTS INSTITUTE OF TECHNOLOGY
# SPDX-License-Identifier: MIT
"""What the probes see of a sweep: a line in a log as each cell starts and ends,
and the dataset the sweep's script ends with. No tool's script knows of the log:
`model.train` writes it, whoever calls it."""

import functools
import json
import os
import time


def _log(event, cell):
    line = json.dumps({"time": time.time(), "event": event, "cell": cell}) + "\n"
    # One write to a file opened to append: lines of several processes stay whole.
    fd = os.open(os.environ["PROBE_LOG"], os.O_CREAT | os.O_WRONLY | os.O_APPEND)
    os.write(fd, line.encode())
    os.close(fd)


def watched(train):
    @functools.wraps(train)
    def wrapper(method, n_train, seed):
        cell = [str(method), int(n_train), int(seed)]
        _log("start", cell)
        time.sleep(float(os.environ.get("PROBE_SLEEP", 0)))
        if os.environ.get("PROBE_FAIL") == json.dumps(cell):
            raise RuntimeError(f"cell {cell} fails")
        value = train(method=cell[0], n_train=cell[1], seed=cell[2])
        _log("end", cell)
        return value

    return wrapper


def report(ds):
    """Save the labeled dataset a script ends with, for the probes to compare."""
    import xarray as xr

    assert isinstance(ds, xr.Dataset), type(ds)
    scores = ds["accuracy"].transpose("method", "n_train", "seed")
    cells = [
        [[str(m), int(n), int(s)], float(scores.loc[m, n, s])]
        for m in scores["method"].values
        for n in scores["n_train"].values
        for s in scores["seed"].values
    ]
    with open(os.environ["PROBE_RESULT"], "w") as f:
        json.dump(cells, f)
