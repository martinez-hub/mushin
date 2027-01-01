from itertools import product

import pandas as pd
from model import train
from probe import report  # probe
from redun import File, task
from redun.scheduler import catch_all

redun_namespace = "digits"

accuracy = task(namespace=redun_namespace, hash_includes=[File("model.py")])(train)


@task(cache=False)
def dataset(cells, scores):
    index = pd.MultiIndex.from_tuples(cells, names=["method", "n_train", "seed"])
    ds = pd.DataFrame({"accuracy": scores}, index).to_xarray()
    report(ds)  # probe
    return ds


@task
def main():
    cells = list(product(["logistic", "forest"], [100, 400], [0, 1, 2]))
    return dataset(cells, catch_all([accuracy(*cell) for cell in cells]))
