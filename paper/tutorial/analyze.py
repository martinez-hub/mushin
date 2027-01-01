import mushin
from mushin.benchmark import compare_methods

ds = mushin.collect("digits_sweep")
print(ds["accuracy"].mean("seed").to_pandas().round(3))

table = compare_methods(ds.sel(n_train=400))
print(table.round(4).to_string(index=False))
