import xyzpy as xyz
from model import train
from probe import report  # probe

if __name__ == "__main__":
    ds = xyz.cultivate(
        train,
        var_names="accuracy",
        data_name="results.h5",
        combos={
            "method": ["logistic", "forest"],
            "n_train": [100, 400],
            "seed": [0, 1, 2],
        },
        raise_errors=False,
        on_existing="reap",
        on_error="raise",
    )
    report(ds)  # probe
