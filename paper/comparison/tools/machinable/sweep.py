from itertools import product

import pandas as pd
from machinable import Project, get
from probe import report  # probe

grid = product(["logistic", "forest"], [100, 400], [0, 1, 2])
cells = [dict(method=method, n_train=n, seed=seed) for method, n, seed in grid]
with Project("."):  # the runs record its git commit only inside this context
    runs = [get("digits", cell).launch() for cell in cells]
    table = pd.DataFrame(cells).assign(accuracy=[r.result("accuracy") for r in runs])

ds = table.set_index(["method", "n_train", "seed"]).to_xarray()
report(ds)  # probe
