The docs now say what these do:

- **`on_error="raise"`** (the resilience guide and `run()`'s docstrings) does not stop the sweep at a failed cell: every cell of its batch still runs, and `run()` raises the first failure's exception once the batch has run. A sweep is one batch unless `hydra.sweeper.max_batch_size` splits it; then the batches after the failing one do not run, and a resume runs them.
- **Running the quickstart's decorator flow** (the quickstart and the README) happens in-process. `examples/parallel_sweep.py` runs it across worker processes, which needs `hydra-joblib-launcher`, which no extra installs.
- **The examples page:** `compare_classifiers` and `study_mnist` need torchvision, which plain `uv run` leaves out.
- **Notebooks** (the README and the docs index): there are eight, not seven, and a test now checks the count.
- **The segmentation guide's three-seed `Study`** uses `test="welch"`, since the default Wilcoxon test cannot reach `p < 0.05` over three seeds.
- **The packing guide's Ray override** needs a `+` (`+hydra.launcher.ray.remote.num_gpus=0.25`).
- **Per-rank seeds** (the multinode guide) reproduce a run only at the same number of GPUs, since each rank seeds `base + rank`.
- **The `min-versions` job** (the install page) runs on pull requests that change code, on Python 3.11.
