from benchopt import BaseSolver
from model import train


class Solver(BaseSolver):
    name = "classifier"
    parameters = {"method": ["logistic", "forest"]}

    def set_objective(self, n_train, seed):
        self.n_train, self.seed = n_train, seed

    def run(self, _):
        self.accuracy = train(self.method, self.n_train, self.seed)

    def get_result(self):
        return dict(accuracy=self.accuracy)
