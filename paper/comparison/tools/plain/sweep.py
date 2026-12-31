import json
from itertools import product
from pathlib import Path

import pandas as pd
from joblib import Parallel, delayed
from model import train
from probe import report  # probe

METHODS = ["logistic", "forest"]
N_TRAIN = [100, 400]
SEEDS = [0, 1, 2]


def cell(method, n_train, seed):
    path = Path("results", f"{method}_{n_train}_{seed}.json")
    if not path.exists():
        accuracy = train(method, n_train, seed)
        path.parent.mkdir(exist_ok=True)
        path.write_text(json.dumps(accuracy))
    return dict(
        method=method,
        n_train=n_train,
        seed=seed,
        accuracy=json.loads(path.read_text()),
    )


if __name__ == "__main__":
    rows = Parallel(n_jobs=1)(
        delayed(cell)(*values) for values in product(METHODS, N_TRAIN, SEEDS)
    )
    table = pd.DataFrame(rows).set_index(["method", "n_train", "seed"])
    ds = table.to_xarray()
    report(ds)  # probe
