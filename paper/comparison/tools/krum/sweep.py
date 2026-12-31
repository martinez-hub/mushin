from itertools import product

from krum.orchestration import Metric, Orchestrator
from model import train
from probe import report  # probe


def accuracy(method, n_train, seed):
    Metric("accuracy").push(0, train(method, n_train, seed))


if __name__ == "__main__":
    with Orchestrator("results") as orch:
        for m, n, s in product(["logistic", "forest"], [100, 400], [0, 1, 2]):
            orch.run(accuracy, method=m, n_train=n, seed=s)
    table = orch.get("accuracy").to_pandas().set_index(["method", "n_train", "seed"])
    ds = table["value"].to_xarray().to_dataset(name="accuracy")
    report(ds)  # probe
