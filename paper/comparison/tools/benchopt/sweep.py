from benchopt import run_benchmark
from benchopt.results import read_results
from probe import report  # probe

if __name__ == "__main__":
    path = run_benchmark(".", n_repetitions=3, n_jobs=1, plot_result=False)
    table = read_results(path).rename(columns=lambda name: name.split("_", 2)[-1])
    ds = table.set_index(["method", "n_train", "rep"])[["accuracy"]].to_xarray()
    ds = ds.rename(rep="seed")
    report(ds)  # probe
