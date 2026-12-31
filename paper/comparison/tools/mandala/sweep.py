from itertools import product

from mandala.imports import Storage, op
from model import train
from probe import report  # probe

train = op(train)
storage = Storage("results.db", deps_path=".")

if __name__ == "__main__":
    scores = []
    for cell in product(["logistic", "forest"], [100, 400], [0, 1, 2]):
        with storage:  # each cell is saved at its end
            scores.append(train(*cell))
    table = storage.cf({"accuracy": scores}).expand_back().df()
    ds = table.set_index(["method", "n_train", "seed"])[["accuracy"]].to_xarray()
    report(ds)  # probe
