import json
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
    path: Meta[Path] = field(default_factory=PathGenerator("result.json"))

    def execute(self):
        accuracy = train(self.method, self.n_train, self.seed)
        self.path.write_text(json.dumps({"accuracy": accuracy}))


if __name__ == "__main__":
    with experiment("results", "study", python_path=["."]) as xp:
        cpu = xp.token("cpu", 1)
        runs = [
            cpu(1, Train.C(method=tag(m), n_train=tag(n), seed=tag(s))).submit()
            for m, n, s in product(["logistic", "forest"], [100, 400], [0, 1, 2])
        ]
    rows = [{**run.tags(), **json.loads(run.path.read_text())} for run in runs]
    table = pd.DataFrame(rows).set_index(["method", "n_train", "seed"])
    ds = table.to_xarray()
    report(ds)  # probe
