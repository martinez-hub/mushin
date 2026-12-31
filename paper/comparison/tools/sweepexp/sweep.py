import xarray as xr
from model import train
from probe import report  # probe
from sweepexp import sweepexp


def study(method, n_train, seed):
    return {"accuracy": train(method, n_train, seed)}


if __name__ == "__main__":
    parts = []
    for seed in [0, 1, 2]:  # a saved sweep refuses a grid that has grown
        grid = {"method": ["logistic", "forest"], "n_train": [100, 400], "seed": [seed]}
        sweep = sweepexp(study, grid, save_path=f"seed_{seed}.pkl", auto_save=True)
        parts.append(sweep.run(["N", "F"]))
    ds = xr.concat(parts, "seed")[["accuracy"]]
    report(ds)  # probe
