from itertools import product
from pathlib import Path

from mandala.imports import Storage, op
from model import train
from probe import report  # probe

train = op(train)
storage = Storage("results.db", deps_path=Path(__file__).parent)

if __name__ == "__main__":
    grid = {"method": ["logistic", "forest"], "n_train": [100, 400], "seed": [0, 1, 2]}
    scores = []
    for cell in product(*grid.values()):
        with storage:  # each cell is saved at its end
            scores.append(train(*cell))
    table = storage.cf({"accuracy": scores}).expand_back().df()
    ds = table.set_index(list(grid))[["accuracy"]].to_xarray()
    report(ds)  # probe
