# Copyright 2023, MASSACHUSETTS INSTITUTE OF TECHNOLOGY
# SPDX-License-Identifier: MIT
"""The experiment that every tool of the comparison runs: a classifier trained
on some of scikit-learn's handwritten digits and scored on the others. It is a
plain function, so that a tool which reads code can read it; `computing` only
tells the probes when a cell starts and ends."""

from probe import computing
from sklearn.datasets import load_digits
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

SPLIT = 0


def train(method, n_train, seed):
    """The accuracy of one method, trained on `n_train` images."""
    with computing(method, n_train, seed):
        X, y = load_digits(return_X_y=True)
        X_train, X_test, y_train, y_test = train_test_split(
            X / 16, y, train_size=n_train, random_state=SPLIT + seed, stratify=y
        )
        if method == "logistic":
            model = LogisticRegression(max_iter=2000)
        else:
            model = RandomForestClassifier(50, random_state=seed)
        model.fit(X_train, y_train)
        return float(model.score(X_test, y_test))
