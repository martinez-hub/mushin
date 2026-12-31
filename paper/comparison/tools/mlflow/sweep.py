from itertools import product

import mlflow
from joblib import Parallel, delayed
from model import train
from probe import report  # probe

METHODS = ["logistic", "forest"]
N_TRAIN = [100, 400]
SEEDS = [0, 1, 2]
FINISHED = "attributes.status = 'FINISHED'"


def cell(**params):
    same = " and ".join(f"params.{name} = '{value}'" for name, value in params.items())
    if not mlflow.search_runs(filter_string=f"{FINISHED} and {same}").empty:
        return
    mlflow.sklearn.autolog()  # here, for joblib's worker processes to have it too
    with mlflow.start_run():
        mlflow.log_params(params)
        mlflow.log_metric("accuracy", train(**params))


if __name__ == "__main__":
    mlflow.set_experiment("digits")
    Parallel(n_jobs=1)(
        delayed(cell)(method=method, n_train=n_train, seed=seed)
        for method, n_train, seed in product(METHODS, N_TRAIN, SEEDS)
    )
    runs = mlflow.search_runs(filter_string=FINISHED)
    runs = runs.rename(columns=lambda name: name.split(".", 1)[-1])
    runs = runs.astype({"n_train": int, "seed": int})
    ds = runs.set_index(["method", "n_train", "seed"])[["accuracy"]].to_xarray()
    report(ds)  # probe
