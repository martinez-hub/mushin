from itertools import product

import pandas as pd
from machinable import get
from probe import report  # probe

grid = product(["logistic", "forest"], [100, 400], [0, 1, 2])
cells = [dict(method=method, n_train=n, seed=seed) for method, n, seed in grid]
runs = [get("digits", cell).launch() for cell in cells]
table = pd.DataFrame(cells).assign(accuracy=[r.result("accuracy") for r in runs])

ds = table.set_index(["method", "n_train", "seed"]).to_xarray()
report(ds)  # probe
