import dvc.api
import pandas as pd
from probe import report  # probe

table = pd.DataFrame(dvc.api.metrics_show().values())
ds = table.set_index(["method", "n_train", "seed"]).to_xarray()
report(ds)  # probe
