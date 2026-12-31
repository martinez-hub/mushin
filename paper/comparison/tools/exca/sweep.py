from itertools import product

import exca
import pandas as pd
import pydantic
from model import train
from probe import report  # probe

METHODS = ["logistic", "forest"]
N_TRAIN = [100, 400]
SEEDS = [0, 1, 2]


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
        for method, n_train, seed in product(METHODS, N_TRAIN, SEEDS):
            cells.append(Cell(method=method, n_train=n_train, seed=seed))
    rows = [
        {**cell.model_dump(exclude={"infra"}), "accuracy": cell.accuracy()}
        for cell in cells
    ]
    ds = pd.DataFrame(rows).set_index(["method", "n_train", "seed"]).to_xarray()
    report(ds)  # probe
