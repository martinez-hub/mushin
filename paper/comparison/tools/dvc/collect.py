import json
from pathlib import Path

import pandas as pd
from probe import report  # probe

cells = [json.loads(path.read_text()) for path in Path("results").glob("*.json")]
ds = pd.DataFrame(cells).set_index(["method", "n_train", "seed"]).to_xarray()
report(ds)  # probe
