from itertools import product

from flow import FlowProject
from model import train
from probe import report  # probe

METHODS = ["logistic", "forest"]
N_TRAIN = [100, 400]
SEEDS = [0, 1, 2]


class Study(FlowProject):
    pass


@Study.post(lambda job: "accuracy" in job.doc)
@Study.operation
def evaluate(job):
    job.doc.accuracy = train(**job.sp)


if __name__ == "__main__":
    study = Study.init_project()
    for method, n_train, seed in product(METHODS, N_TRAIN, SEEDS):
        study.open_job(dict(method=method, n_train=n_train, seed=seed)).init()
    study.run()
    table = study.to_dataframe(sp_prefix="", doc_prefix="")
    ds = table.set_index(["method", "n_train", "seed"]).to_xarray()
    report(ds)  # probe
