from itertools import product

from flow import FlowProject
from model import train
from probe import report  # probe


class Study(FlowProject):
    pass


@Study.post(lambda job: "accuracy" in job.doc)
@Study.operation
def evaluate(job):
    job.doc.accuracy = train(**job.sp)


if __name__ == "__main__":
    study = Study.init_project()
    for m, n, s in product(["logistic", "forest"], [100, 400], [0, 1, 2]):
        study.open_job(dict(method=m, n_train=n, seed=s)).init()
    study.run()
    table = study.to_dataframe(sp_prefix="", doc_prefix="")
    ds = table.set_index(["method", "n_train", "seed"]).to_xarray()
    report(ds)  # probe
