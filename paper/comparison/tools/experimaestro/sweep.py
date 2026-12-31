from itertools import product
from pathlib import Path

import pandas as pd
from experimaestro import Meta, Param, PathGenerator, Task, experiment, field, tag
from model import train
from probe import report  # probe


class Train(Task):
    method: Param[str]
    n_train: Param[int]
    seed: Param[int]
    path: Meta[Path] = field(default_factory=PathGenerator("accuracy.txt"))

    def execute(self):
        self.path.write_text(str(train(self.method, self.n_train, self.seed)))


if __name__ == "__main__":
    with experiment("results", "study"):
        runs = [
            Train.C(method=tag(m), n_train=tag(n), seed=tag(s)).submit()
            for m, n, s in product(["logistic", "forest"], [100, 400], [0, 1, 2])
        ]
    rows = [{**run.tags(), "accuracy": float(run.path.read_text())} for run in runs]
    ds = pd.DataFrame(rows).set_index(["method", "n_train", "seed"]).to_xarray()
    report(ds)  # probe
