from benchopt import run_benchmark
from benchopt.results import read_results
from probe import report  # probe

COLUMNS = {
    "p_solver_method": "method",
    "p_dataset_n_train": "n_train",
    "idx_rep": "seed",
    "objective_accuracy": "accuracy",
}

if __name__ == "__main__":
    path = run_benchmark(".", n_repetitions=3, n_jobs=1, plot_result=False)
    table = read_results(path)[list(COLUMNS)].rename(columns=COLUMNS)
    ds = table.set_index(["method", "n_train", "seed"]).to_xarray()
    report(ds)  # probe
