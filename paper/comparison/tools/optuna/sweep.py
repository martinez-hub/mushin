from itertools import product

import optuna
from model import train
from optuna.trial import TrialState
from probe import report  # probe

GRID = {"method": ["logistic", "forest"], "n_train": [100, 400], "seed": [0, 1, 2]}


def objective(trial):
    return train(
        method=trial.suggest_categorical("method", GRID["method"]),
        n_train=trial.suggest_int("n_train", 1, 1000),
        seed=trial.suggest_int("seed", 0, 1000),
    )


if __name__ == "__main__":
    study = optuna.create_study(
        study_name="digits",
        storage=optuna.storages.JournalStorage(
            optuna.storages.journal.JournalFileBackend("study.log")
        ),
        direction="maximize",
        load_if_exists=True,
    )

    # Queue the cells that have no result, whether new, failed or cut off by a kill.
    kept = study.get_trials(states=[TrialState.COMPLETE, TrialState.WAITING])
    for values in product(*GRID.values()):
        cell = dict(zip(GRID, values, strict=True))
        if cell not in [trial.user_attrs for trial in kept]:
            study.enqueue_trial(cell, user_attrs=cell)
    queue = study.get_trials(states=[TrialState.WAITING])
    study.optimize(objective, n_trials=len(queue), n_jobs=1, catch=Exception)

    trials = study.trials_dataframe(multi_index=True)
    table = trials["params"].assign(accuracy=trials["value"]).dropna()
    ds = table.set_index(list(GRID)).to_xarray()
    report(ds)  # probe
