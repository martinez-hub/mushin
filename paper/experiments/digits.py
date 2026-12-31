# Copyright 2023, MASSACHUSETTS INSTITUTE OF TECHNOLOGY
# SPDX-License-Identifier: MIT
"""The paper's worked example: three classifiers, four training-set sizes and
ten seeds on scikit-learn's digits, from the sweep to the comparison.

    python digits.py [working_dir]
"""

# [listing]
import sys

from sklearn.datasets import load_digits
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC

import mushin
from mushin.benchmark import compare_methods

MODELS = {
    "logistic": lambda seed: LogisticRegression(max_iter=5000),
    "forest": lambda seed: RandomForestClassifier(random_state=seed),
    "svm": lambda seed: SVC(),
}


@mushin.sweep
def experiment(method, n_train, seed):
    X, y = load_digits(return_X_y=True)
    X_train, X_test, y_train, y_test = train_test_split(
        X / 16, y, train_size=n_train, test_size=500, random_state=seed, stratify=y
    )
    model = MODELS[method](seed).fit(X_train, y_train)
    return dict(accuracy=model.score(X_test, y_test))


if __name__ == "__main__":
    ds = experiment.run(
        method=mushin.multirun(["logistic", "forest", "svm"]),
        n_train=mushin.multirun([50, 100, 200, 400]),
        seed=mushin.multirun(range(10)),
        working_dir=sys.argv[1],
        resume=True,
    )
    mean = ds["accuracy"].mean("seed")  # dims: method, n_train
    table = compare_methods(ds.sel(n_train=400))
    # [end]
    from common import save

    rows = table.to_dict("records")
    print(mean.to_pandas(), table.to_string(), sep="\n")
    save(
        "digits",
        {
            "method": ds["method"].values.tolist(),
            "n_train": ds["n_train"].values.tolist(),
            "accuracy": ds["accuracy"].values.tolist(),
            "comparison": rows,
        },
    )
