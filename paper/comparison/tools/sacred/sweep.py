import json
from itertools import product
from pathlib import Path

import pandas as pd
from model import train
from probe import report  # probe
from sacred import Experiment
from sacred.observers import FileStorageObserver

GRID = dict(method=["logistic", "forest"], n_train=[100, 400], seed=[0, 1, 2])

ex = Experiment("study")
ex.observers.append(FileStorageObserver("runs"))


@ex.main
def main(method, n_train, seed):
    return train(method, n_train, seed)


def completed():
    """The accuracy of each completed run, by cell."""
    scores = {}
    for path in Path("runs").glob("*/run.json"):
        try:
            run = json.loads(path.read_text())
        except json.JSONDecodeError:  # killed while Sacred was rewriting it
            continue
        if run["status"] == "COMPLETED":
            config = json.loads(path.with_name("config.json").read_text())
            scores[tuple(config[name] for name in GRID)] = run["result"]
    return scores


if __name__ == "__main__":
    done = completed()
    for cell in product(*GRID.values()):
        if cell not in done:
            ex.run(config_updates=dict(zip(GRID, cell, strict=True)))
    scores = pd.Series(completed(), name="accuracy").rename_axis(list(GRID))
    ds = scores.to_xarray().to_dataset()
    report(ds)  # probe
