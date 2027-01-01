from models import accuracy

import mushin


@mushin.sweep
def digits(method, n_train, seed):
    return dict(accuracy=accuracy(method, n_train, seed))


if __name__ == "__main__":
    ds = digits.run(
        method=mushin.multirun(["logistic", "forest", "svm"]),
        n_train=mushin.multirun([50, 100, 200, 400]),
        seed=mushin.multirun(range(10)),
        working_dir="digits_sweep",
        resume=True,
    )
    print(ds)
    ds.to_dataframe().to_csv("digits.csv")
