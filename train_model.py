"""Train a daily Deep Forest model or evaluate it by sample-based ten-fold validation."""
import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from deepforest import CascadeForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, train_test_split

from data_utils import features, station_samples


# ===== Input and output =====
path_data = Path("data/stations.pkl")
path_model = Path("models/surface.pkl")
train_size = 0.95
output_folder = Path("results/cv")


def metrics(observed, predicted):
    return {
        "r2": r2_score(observed, predicted),
        "rmse": np.sqrt(mean_squared_error(observed, predicted)),
        "mae": mean_absolute_error(observed, predicted),
    }


def cross_validate(data):
    output_folder.mkdir(parents=True, exist_ok=True)
    predictions = output_folder / "sample_10fold_oof.csv"
    scores = output_folder / "sample_10fold_metrics.csv"
    if predictions.exists() or scores.exists():
        raise FileExistsError("Use a fresh validation output folder.")

    X = data[features].to_numpy(dtype=np.float32)
    y = data["site"].to_numpy(dtype=np.float32)
    if not isinstance(data.index, pd.DatetimeIndex):
        raise ValueError("Use a DatetimeIndex or a time column for validation.")
    result = data[["longitude", "latitude"]].reset_index(drop=True)
    result.insert(0, "time", data.index)
    result["observed"] = y
    predicted = np.empty_like(y)
    folds = np.zeros(len(y), dtype=np.uint8)
    rows = []

    cv = KFold(n_splits=10, shuffle=True, random_state=42)
    for fold, (train, test) in enumerate(cv.split(X), 1):
        model = CascadeForestRegressor(n_jobs=-1, partial_mode=True, random_state=42)
        try:
            model.fit(X[train], y[train])
            predicted[test] = np.asarray(model.predict(X[test])).ravel()
        finally:
            model.clean()
        folds[test] = fold
        rows.append({"fold": fold, "n": len(test), **metrics(y[test], predicted[test])})
        print("Completed fold", fold, flush=True)

    result["predicted"] = predicted
    result["fold"] = folds
    result.sort_values(["time", "latitude", "longitude"], inplace=True)
    result.to_csv(predictions, index=False)
    rows.append({"fold": "overall", "n": len(y), **metrics(result.observed, result.predicted)})
    pd.DataFrame(rows).to_csv(scores, index=False)
    print(rows[-1])


def train_model(data):
    path_model.parent.mkdir(parents=True, exist_ok=True)
    if path_model.exists():
        raise FileExistsError(path_model)

    # ===== Prepare the 20 predictors and surface observations =====
    X = data[features].values
    y = data["site"].values
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, train_size=train_size, random_state=42
    )

    # ===== Train and evaluate Deep Forest =====
    model = CascadeForestRegressor(n_jobs=-1)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test, y_pred)
    print("MSE:", mse)
    print("RMSE:", rmse)
    print("R2:", r2)

    joblib.dump(model, path_model)
    print("Saved", path_model)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cv", action="store_true", help="Run ten-fold validation only")
    args = parser.parse_args()
    data = station_samples(path_data)
    if args.cv:
        cross_validate(data)
    else:
        train_model(data)
