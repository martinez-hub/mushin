import json
from pathlib import Path

import pandas as pd
from hydra.core.hydra_config import HydraConfig
from hydra_zen import launch, make_config, multirun, zen
from model import train
from probe import report  # probe


def cell(method, n_train, seed):
    path = Path(HydraConfig.get().runtime.output_dir, "accuracy.json")
    if not path.exists():
        path.write_text(json.dumps(train(method, n_train, seed)))
    return json.loads(path.read_text())


if __name__ == "__main__":
    (jobs,) = launch(
        make_config("method", "n_train", "seed"),
        zen(cell),
        overrides={
            "method": multirun(["logistic", "forest"]),
            "n_train": multirun([100, 400]),
            "seed": multirun([0, 1, 2]),
            "hydra.sweep.dir": "results",
            "hydra.sweep.subdir": "${hydra.job.override_dirname}",
        },
        multirun=True,
        version_base="1.3",
    )
    table = pd.DataFrame({**job.cfg, "accuracy": job.return_value} for job in jobs)
    ds = table.set_index(["method", "n_train", "seed"]).to_xarray()
    report(ds)  # probe
