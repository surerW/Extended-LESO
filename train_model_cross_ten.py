"""Sample-based ten-fold cross-validation of the daily surface model."""
import argparse
from pathlib import Path
import gc
import os

import numpy as np
import pandas as pd
from deepforest import CascadeForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold

from features import SURFACE_FEATURES, station_samples


def metrics(observed, predicted):
    return {
        "r2": r2_score(observed, predicted),
        "rmse": np.sqrt(mean_squared_error(observed, predicted)),
        "mae": mean_absolute_error(observed, predicted),
    }


def run_cross_validation(path, output_folder):
    fold_folder = output_folder / "folds"
    fold_folder.mkdir(parents=True, exist_ok=False)
    data = station_samples(path)
    X = data[SURFACE_FEATURES].values.astype(np.float32)
    y = data["site"].values.astype(np.float32)
    time = pd.to_datetime(data.index).to_numpy()
    longitude = data["longitude"].values
    latitude = data["latitude"].values

    cv = KFold(n_splits=10, shuffle=True, random_state=42)
    for fold, (train_index, test_index) in enumerate(cv.split(X), 1):
        fold_path = os.path.join(fold_folder, f"fold_{fold:02d}.pkl")
        print(
            f"Surface fold {fold:02d}: "
            f"train={len(train_index):,}, test={len(test_index):,}",
            flush=True,
        )
        model = CascadeForestRegressor(
            n_jobs=-1,
            partial_mode=True,
            random_state=42,
        )
        model.fit(X[train_index], y[train_index])
        prediction = np.asarray(model.predict(X[test_index])).reshape(-1)

        result = pd.DataFrame({
            "time": time[test_index],
            "longitude": longitude[test_index],
            "latitude": latitude[test_index],
            "observed": y[test_index],
            "predicted": prediction.astype(np.float32),
            "fold": np.uint8(fold),
        })
        result.to_pickle(fold_path)
        score = metrics(result["observed"], result["predicted"])
        print(
            f"saved fold {fold:02d}: R2={score['r2']:.4f}, "
            f"RMSE={score['rmse']:.4f}, MAE={score['mae']:.4f}",
            flush=True,
        )
        model.clean()
        del model, prediction, result
        gc.collect()

    fold_files = [
        os.path.join(fold_folder, f"fold_{fold:02d}.pkl")
        for fold in range(1, 11)
    ]
    if not all(os.path.exists(path) for path in fold_files):
        raise RuntimeError("Missing results: not all ten fold results were created")

    oof = pd.concat([pd.read_pickle(path) for path in fold_files], ignore_index=True)
    oof = oof.sort_values(["time", "latitude", "longitude"]).reset_index(drop=True)
    oof_path = os.path.join(output_folder, "sample_10fold_oof.pkl")
    csv_path = os.path.join(output_folder, "sample_10fold_oof.csv")
    oof.to_pickle(oof_path)
    oof.to_csv(csv_path, index=False)

    rows = []
    for fold, group in oof.groupby("fold"):
        rows.append({"fold": int(fold), "n": len(group), **metrics(
            group["observed"], group["predicted"]
        )})
    rows.append({"fold": "overall", "n": len(oof), **metrics(
        oof["observed"], oof["predicted"]
    )})
    metric_table = pd.DataFrame(rows)
    metric_path = os.path.join(output_folder, "sample_10fold_metrics.csv")
    metric_table.to_csv(metric_path, index=False)
    print(metric_table.to_string(index=False), flush=True)
    print(f"saved OOF: {oof_path}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="Matched station table (.pkl)")
    parser.add_argument("--out", type=Path, default=Path("results/cv"))
    args = parser.parse_args()
    run_cross_validation(args.data, args.out)
