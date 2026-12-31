import json
from pathlib import Path

import pandas as pd
from model import train
from probe import report  # probe

GRID = {"method": ["logistic", "forest"], "n_train": [100, 400], "seed": [0, 1, 2]}


def cell(method, n_train, seed):
    path = Path("results", f"{method}_{n_train}_{seed}.json")
    if not path.exists():
        path.parent.mkdir(exist_ok=True)
        path.write_text(json.dumps(train(method, n_train, seed)))
    return json.loads(path.read_text())


if __name__ == "__main__":
    index = pd.MultiIndex.from_product(GRID.values(), names=GRID)
    scores = [cell(*values) for values in index]
    ds = pd.DataFrame({"accuracy": scores}, index=index).to_xarray()
    report(ds)  # probe
