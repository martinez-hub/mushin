from itertools import product

import pandas as pd
from model import train
from probe import report  # probe
from redun import task
from redun.scheduler import catch_all

redun_namespace = "digits"

accuracy = task(namespace=redun_namespace)(train)


@task(cache=False)
def dataset(rows):
    ds = pd.DataFrame(rows).set_index(["method", "n_train", "seed"]).to_xarray()
    report(ds)  # probe
    return ds


@task
def main():
    grid = product(["logistic", "forest"], [100, 400], [0, 1, 2])
    cells = [dict(method=method, n_train=n, seed=seed) for method, n, seed in grid]
    rows = [{**cell, "accuracy": accuracy(**cell)} for cell in cells]
    return dataset(catch_all(rows))
