import os
from pathlib import Path

import pandas as pd
from model import train
from probe import report  # probe
from ray import tune

RESULTS = Path("results").absolute()
GRID = {"method": ["logistic", "forest"], "n_train": [100, 400], "seed": [0, 1, 2]}
CELLS = pd.MultiIndex.from_product(GRID.values(), names=GRID)


def study(config):
    return {**config["cell"], "accuracy": train(**config["cell"])}


def finish(tuner):
    """Run the trials that an experiment has left, and return its table."""
    table = tuner.fit().get_dataframe()
    return table.reindex(columns=[*CELLS.names, "accuracy"]).set_index(CELLS.names)


if __name__ == "__main__":
    # A killed run loses the trials that ended since the last snapshot of the
    # experiment, by default every 10 seconds or more.
    os.environ["TUNE_GLOBAL_CHECKPOINT_S"] = "0"
    # An experiment is restored as it was submitted, so the cells that no earlier one
    # has a result for, new to the grid or failed, are submitted as another.
    tables = [
        finish(tune.Tuner.restore(str(experiment), study))
        for experiment in RESULTS.glob("*")
    ]
    finished = [cell for table in tables for cell in table.index]
    missing = CELLS.drop(finished, errors="ignore").to_frame().to_dict("records")
    if missing:
        tuner = tune.Tuner(
            study,
            param_space={"cell": tune.grid_search(missing)},
            run_config=tune.RunConfig(storage_path=RESULTS),
        )
        tables.append(finish(tuner))
    ds = pd.concat(tables).reindex(CELLS).to_xarray()
    report(ds)  # probe
