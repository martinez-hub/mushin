import pandas as pd
from checkpointer import checkpoint
from joblib import Parallel, delayed
from model import train
from probe import report  # probe

GRID = {"method": ["logistic", "forest"], "n_train": [100, 400], "seed": [0, 1, 2]}

if __name__ == "__main__":
    cell = checkpoint(directory="cache", capture=True)(train)
    index = pd.MultiIndex.from_product(GRID.values(), names=GRID)
    scores = Parallel(n_jobs=1)(delayed(cell)(*values) for values in index)
    ds = pd.DataFrame({"accuracy": scores}, index=index).to_xarray()
    report(ds)  # probe
