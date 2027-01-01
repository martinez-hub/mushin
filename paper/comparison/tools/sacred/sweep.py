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
    return [method, n_train, seed, train(method, n_train, seed)]


def completed():
    """The accuracy of each completed run, by cell."""
    runs = [json.loads(path.read_text()) for path in Path("runs").glob("*/run.json")]
    rows = [run["result"] for run in runs if run["status"] == "COMPLETED"]
    return pd.DataFrame(rows, columns=[*GRID, "accuracy"]).set_index(list(GRID))


if __name__ == "__main__":
    done = completed().index
    for cell in product(*GRID.values()):
        if cell not in done:
            ex.run(config_updates=dict(zip(GRID, cell, strict=True)))
    ds = completed().to_xarray()
    report(ds)  # probe
