import json
from pathlib import Path

import hydra
import pandas as pd
from hydra.core.hydra_config import HydraConfig
from model import train
from probe import report  # probe


@hydra.main(version_base=None, config_path=".", config_name="config")
def cell(cfg):
    path = Path(HydraConfig.get().runtime.output_dir, "result.json")
    if not path.exists():
        path.write_text(json.dumps(dict(cfg, accuracy=train(**cfg))))


if __name__ == "__main__":
    cell()
    rows = [json.loads(p.read_text()) for p in Path("results").glob("*/result.json")]
    ds = pd.DataFrame(rows).set_index(["method", "n_train", "seed"]).to_xarray()
    report(ds)  # probe
