from machinable import Interface
from model import train
from pydantic import BaseModel


class Digits(Interface):
    class Config(BaseModel):
        method: str
        n_train: int
        seed: int

    def __call__(self):
        cell = self.config
        self.save_result("accuracy", train(cell.method, cell.n_train, cell.seed))
