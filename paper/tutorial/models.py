from sklearn.datasets import load_digits
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC

X, y = load_digits(return_X_y=True)
MODELS = {
    "logistic": lambda seed: LogisticRegression(max_iter=2000),
    "forest": lambda seed: RandomForestClassifier(random_state=seed),
    "svm": lambda seed: SVC(),
}


def accuracy(method, n_train, seed):
    """Train one method on `n_train` images; its accuracy on the others."""
    X_train, X_test, y_train, y_test = train_test_split(
        X / 16, y, train_size=n_train, random_state=seed, stratify=y
    )
    return MODELS[method](seed).fit(X_train, y_train).score(X_test, y_test)
