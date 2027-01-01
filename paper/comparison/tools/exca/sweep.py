from itertools import product

import exca
import pandas as pd
import pydantic
from model import train
from probe import report  # probe


class Cell(pydantic.BaseModel):
    method: str = "logistic"
    n_train: int = 100
    seed: int = 0
    infra: exca.TaskInfra = exca.TaskInfra(folder="results", mode="retry")

    @infra.apply
    def accuracy(self) -> float:
        return train(self.method, self.n_train, self.seed)


if __name__ == "__main__":
    with Cell().infra.job_array() as cells:
        for m, n, s in product(["logistic", "forest"], [100, 400], [0, 1, 2]):
            cells.append(Cell(method=m, n_train=n, seed=s))
    rows = [(c.method, c.n_train, c.seed, c.accuracy()) for c in cells]
    table = pd.DataFrame(rows, columns=["method", "n_train", "seed", "accuracy"])
    ds = table.set_index(["method", "n_train", "seed"]).to_xarray()
    report(ds)  # probe
