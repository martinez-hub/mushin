import os
from pathlib import Path

import pandas as pd
from model import train
from probe import report  # probe
from ray import tune

RESULTS = Path("results").absolute()
GRID = {
    "method": tune.grid_search(["logistic", "forest"]),
    "n_train": tune.grid_search([100, 400]),
}


def study(config):
    return {**config, "accuracy": train(**config)}


if __name__ == "__main__":
    # A killed run loses the trials that ended since the last snapshot of the
    # experiment, by default every 10 seconds or more.
    os.environ["TUNE_GLOBAL_CHECKPOINT_S"] = "0"
    # An experiment takes no new cells, so each seed is one of its own.
    tables = []
    for seed in [0, 1, 2]:
        path = RESULTS / f"seed_{seed}"
        if tune.Tuner.can_restore(path):
            tuner = tune.Tuner.restore(str(path), study, restart_errored=True)
        else:
            run = tune.RunConfig(name=path.name, storage_path=RESULTS)
            space = {**GRID, "seed": seed}
            tuner = tune.Tuner(study, param_space=space, run_config=run)
        tables.append(tuner.fit().get_dataframe())
    table = pd.concat(tables).set_index(["method", "n_train", "seed"])
    ds = table[["accuracy"]].to_xarray()
    report(ds)  # probe
