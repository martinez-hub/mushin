import sys

import xarray as xr
from model import train
from probe import report  # probe
from xsweep import SweepPolicy, sweep


@sweep(
    "loop(method, n_train, seed) -> accuracy()",
    store_chunks={"method": 1, "n_train": 1, "seed": 1},
    force_unlock="--unlock" in sys.argv,
)
def study(method, n_train, seed):
    return train(method, n_train, seed)


if __name__ == "__main__":
    # A store refuses a larger grid, so each seed gets one of its own.
    parts = []
    for seed in [0, 1, 2]:
        grid = {"method": ["logistic", "forest"], "n_train": [100, 400], "seed": [seed]}
        store = SweepPolicy(store=f"results/seed_{seed}.zarr")
        parts.append(study(xr.Dataset(coords=grid), policy=store))
    ds = xr.concat(parts, "seed")
    report(ds)  # probe
