from benchopt import BaseDataset


class Dataset(BaseDataset):
    name = "digits"
    parameters = {"n_train": [100, 400]}

    def get_data(self):
        return dict(n_train=self.n_train)
