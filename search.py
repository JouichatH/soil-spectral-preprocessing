"""Compare MIR recipes using complete titration curves as validation groups."""

from pathlib import Path

import numpy as np
import pandas as pd
from cubist import Cubist
from sklearn.cross_decomposition import PLSRegression
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from threadpoolctl import threadpool_limits

from example import example
from preprocessing import RECIPES, transform


def split_soils(readings, seed=42):
    split = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=seed)
    dev, test = next(split.split(readings, groups=readings["soil_id"]))
    return readings.iloc[dev], readings.iloc[test]


def soil_rmse(rows, predicted):
    """Give every soil equal weight even if titration schedules have different lengths."""
    observed = rows["ph"] - rows["initial_ph"]
    predicted = np.asarray(predicted).reshape(-1)
    if predicted.size != len(rows):
        raise ValueError("Expected one prediction per reading.")
    squared = (observed - predicted) ** 2
    if not np.isfinite(squared).all():
        raise ValueError("Cannot score incomplete predictions.")
    return np.sqrt(squared.groupby(rows["soil_id"]).mean().mean())


def features(scans, train, query, recipe, *, initial=True, step=10):
    if step < 1:
        raise ValueError("Channel step must be positive.")
    grid = scans.columns.to_numpy(dtype=float)
    # Average soils, not titration rows. A longer curve gets no extra say in the reference.
    reference = None
    if recipe == "MSC":
        reference = scans.loc[train["soil_id"].unique()].mean().to_numpy()

    def design(rows):
        spectra = scans.loc[rows["soil_id"].unique()]
        y = transform(spectra, grid, recipe, reference=reference)
        # Filter at full resolution, then keep every tenth channel for a compact demo.
        repeated = y[spectra.index.get_indexer(rows["soil_id"]), ::step]
        data = pd.DataFrame(repeated, columns=[f"mir_{i}" for i in range(repeated.shape[1])])
        data["volume_ml"] = rows["volume_ml"].to_numpy()
        if initial:
            data.insert(len(data.columns) - 1, "initial_ph", rows["initial_ph"].to_numpy())
        return data

    return design(train), design(query)


def predict(name, train, x_train, x_query, **options):
    if name == "Cubist":
        model = Cubist(
            n_committees=options.get("committees", 5),
            neighbors=options.get("neighbors") or None,
            random_state=42,
        )
    elif name in ("PLS-2", "PLS-5", "PLS-10", "PLSR"):
        n = options["components"] if name == "PLSR" else int(name.split("-")[1])
        if n >= min(x_train.shape):
            raise ValueError("Too few training rows or predictors for this PLS model.")
        model = PLSRegression(n_components=n, scale=True)
    else:
        raise ValueError(f"Unknown model {name!r}.")
    model.fit(x_train, (train["ph"] - train["initial_ph"]).to_numpy())
    return np.asarray(model.predict(x_query)).ravel()


def compare(
    scans,
    dev,
    models=("PLS-2", "PLS-5", "PLS-10", "Cubist"),
    *,
    recipes=RECIPES,
    initial=True,
    step=10,
    n_splits=5,
):
    """Rank candidates on identical development folds. No test outcomes are needed."""
    folds = list(GroupKFold(n_splits=n_splits).split(dev, groups=dev["soil_id"]))
    scores = []
    for recipe in recipes:
        predictions = {name: np.full(len(dev), np.nan) for name in models}
        for fit, val in folds:
            train, valid = dev.iloc[fit], dev.iloc[val]
            x_train, x_valid = features(scans, train, valid, recipe, initial=initial, step=step)
            for name in models:
                predictions[name][val] = predict(name, train, x_train, x_valid)
        for name, oof in predictions.items():
            scores.append(
                {
                    "recipe": recipe,
                    "model": name,
                    "cv_rmse": soil_rmse(dev, oof),
                    **{
                        f"fold_{i}": soil_rmse(dev.iloc[val], oof[val])
                        for i, (_, val) in enumerate(folds, 1)
                    },
                }
            )
    return pd.DataFrame(scores).sort_values("cv_rmse", kind="stable", ignore_index=True)


def run(scans, readings):
    if scans.index.hasnans or not scans.index.is_unique:
        raise ValueError("Supply one averaged scan per soil.")
    if readings["soil_id"].nunique() < 7 or not readings["soil_id"].isin(scans.index).all():
        raise ValueError("Need at least seven soils and a matching scan for every soil.")
    if not np.isfinite(readings[["volume_ml", "initial_ph", "ph"]].to_numpy(float)).all():
        raise ValueError("Missing or non-finite measurements.")
    if (readings["volume_ml"] < 0).any() or (
        readings.groupby("soil_id").initial_ph.nunique() != 1
    ).any():
        raise ValueError("Check doses and starting pH within each soil.")

    dev, test = split_soils(readings)
    with threadpool_limits(limits=1, user_api="blas"):
        scores = compare(scans.loc[dev["soil_id"].unique()], dev)
        best = scores.iloc[0]
        x_dev, x_test = features(scans, dev, test, best.recipe)
        predicted = predict(best.model, dev, x_dev, x_test)
    return scores, test.assign(predicted_gain=predicted)


if __name__ == "__main__":
    scans, readings = example()
    scores, test = run(scans, readings)
    print("Measured MIR spectra, simulated titrations  |  Development RMSE in pH units")
    print(scores.to_string(index=False, float_format="{:.4f}".format))
    best = scores.iloc[0]
    print(f"Selected {best.recipe} with {best.model}")
    error = soil_rmse(test, test.predicted_gain)
    print(f"Held-out RMSE on {test.soil_id.nunique()} soils: {error:.4f}")
    Path("out").mkdir(exist_ok=True)
    scores.to_csv("out/development.csv", index=False)
    test.to_csv("out/held_out.csv", index=False)
