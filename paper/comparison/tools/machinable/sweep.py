from machinable import Project, get
from probe import report  # probe

with Project("."):  # the runs record its git commit only inside this context
    grid = get("digits", "~~grid")
    grid.launch()
    runs = grid.all()
    table = runs.as_dataframe().rename(columns=lambda c: c.removeprefix("config."))
    table["accuracy"] = runs.map(lambda run: run.result("accuracy"))

ds = table.set_index(["method", "n_train", "seed"])[["accuracy"]].to_xarray()
report(ds)  # probe
