from digits import digits

import mushin

# [submit]
digits.run(
    method=mushin.multirun(["logistic", "forest", "svm"]),
    n_train=mushin.multirun([50, 100, 200, 400]),
    seed=mushin.multirun(range(10)),
    working_dir="digits_slurm",
    launcher="submitit_slurm",
    launcher_config=mushin.slurm(cpus=1, mem_gb=1, timeout_min=10, cells_per_job=30),
    wait=False,
)
# [end]
