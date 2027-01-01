from benchopt import BaseObjective


class Objective(BaseObjective):
    name = "Digits classification"
    sampling_strategy = "run_once"

    def set_data(self, n_train):
        self.n_train = n_train

    def get_objective(self):
        return dict(n_train=self.n_train, seed=self.repetition_)

    def evaluate_result(self, accuracy):
        return dict(accuracy=accuracy)
