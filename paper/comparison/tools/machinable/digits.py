from itertools import product

from machinable import Interface
from model import train
from pydantic import BaseModel


class Digits(Interface):
    class Config(BaseModel):
        method: str
        n_train: int
        seed: int

    @staticmethod
    def axis_grid():
        cells = product(["logistic", "forest"], [100, 400], [0, 1, 2])
        return [dict(method=m, n_train=n, seed=s) for m, n, s in cells]

    def __call__(self):
        cell = self.config
        self.save_result("accuracy", train(cell.method, cell.n_train, cell.seed))
