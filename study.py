"""Compare the nine study transformations for spectral and hybrid titration models."""

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

from example import example
from preprocessing import PAPER, align
from search import compare, features, predict, soil_rmse, split_soils


def study_grid(scans):
    """Use the 1.5 cm^-1 spacing within the study window, without extrapolating."""
    grid = np.arange(650, 3950.01, 1.5)
    y = align(scans.columns.to_numpy(float), scans, grid)
    return pd.DataFrame(y, index=scans.index, columns=grid)


def tune(scans, dev, initial, step, trials):
    """Tune each learner separately for each pretreatment on five development folds."""
    import optuna

    rows = []
    folds = list(GroupKFold(5).split(dev, groups=dev.soil_id))
    for recipe in PAPER:

        def objective(t):
            if method == "PLSR":
                width = (scans.shape[1] - 1) // step + 2 + int(initial)
                upper = min(50, width - 1, min(len(i) for i, _ in folds) - 1)
                params = {"components": t.suggest_int("components", 2, upper)}
            else:
                params = {
                    "committees": t.suggest_int("committees", 1, 20),
                    "neighbors": t.suggest_int("neighbors", 0, 9),
                }
            p = np.full(len(dev), np.nan)
            for train, test in folds:
                a, b = dev.iloc[train], dev.iloc[test]
                x, z = features(scans, a, b, recipe, initial=initial, step=step)
                p[test] = predict(method, a, x, z, **params)
            return soil_rmse(dev, p)

        for method in ("PLSR", "Cubist"):
            study = optuna.create_study(sampler=optuna.samplers.TPESampler(seed=42))
            study.optimize(objective, n_trials=trials)
            rows.append(
                dict(
                    recipe=recipe,
                    model=method,
                    cv_rmse=study.best_value,
                    options=study.best_params,
                )
            )
    return pd.DataFrame(rows).sort_values("cv_rmse", kind="stable", ignore_index=True)


def assess(scans, readings, *, step=1, trials=0, models=("PLS-2", "PLS-5", "PLS-10", "Cubist")):
    """Lock one choice per input set before assessing any held-out responses."""
    if not scans.index.is_unique or readings.soil_id.isna().any():
        raise ValueError("Supply complete soil IDs and one averaged scan per soil.")
    dev, test = split_soils(readings)
    if readings.soil_id.nunique() < 10 or dev.soil_id.nunique() < 5:
        raise ValueError("Need ten soils overall and five development soils.")
    ranks, results = [], []
    for initial in [False, True]:
        name = "Hybrid" if initial else "Spectral"
        if trials:
            table = tune(scans, dev, initial, step, trials)
        else:
            table = compare(scans, dev, models, recipes=PAPER, initial=initial, step=step)
        ranks.append(table.assign(inputs=name))
    for initial, table in zip([False, True], ranks):
        best = table.iloc[0]

        def evaluate(train, query):
            x, z = features(scans, train, query, best.recipe, initial=initial, step=step)
            return predict(best.model, train, x, z, **best.get("options", {}))

        heldout = evaluate(dev, test)
        oof = np.full(len(readings), np.nan)
        fold_scores = []
        for fit, val in GroupKFold(10).split(readings, groups=readings.soil_id):
            valid = readings.iloc[val]
            oof[val] = evaluate(readings.iloc[fit], valid)
            fold_scores.append(soil_rmse(valid, oof[val]))
        results.append(
            dict(
                inputs=best.inputs,
                recipe=best.recipe,
                model=best.model,
                holdout_rmse=soil_rmse(test, heldout),
                tenfold_mean_rmse=np.mean(fold_scores),
                tenfold_pooled_rmse=soil_rmse(readings, oof),
            )
        )
    return pd.concat(ranks, ignore_index=True), pd.DataFrame(results)


if __name__ == "__main__":
    scans, readings = example()
    with threadpool_limits(limits=1, user_api="blas"):
        ranking, results = assess(study_grid(scans), readings, step=10)
    print("Measured spectra with simulated responses")
    print(results.to_string(index=False))
