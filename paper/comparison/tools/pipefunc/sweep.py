from model import train
from pipefunc import PipeFunc, Pipeline
from probe import report  # probe

accuracy = PipeFunc(
    train,
    "accuracy",
    mapspec="method[method], n_train[n_train], seed[seed] -> accuracy[method, n_train, seed]",
    cache=True,
)

if __name__ == "__main__":
    study = Pipeline([accuracy], cache_type="disk", cache_kwargs={"cache_dir": "cache"})
    grid = {"method": ["logistic", "forest"], "n_train": [100, 400], "seed": [0, 1, 2]}
    ds = study.map(grid).to_xarray()
    report(ds)  # probe
