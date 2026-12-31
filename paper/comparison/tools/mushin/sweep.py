from model import train
from probe import report  # probe

import mushin


@mushin.sweep
def study(method, n_train, seed):
    return dict(accuracy=train(method, n_train, seed))


if __name__ == "__main__":
    ds = study.run(
        method=mushin.multirun(["logistic", "forest"]),
        n_train=mushin.multirun([100, 400]),
        seed=mushin.multirun([0, 1, 2]),
        working_dir="results",
        resume=True,
    )
    report(ds)  # probe
