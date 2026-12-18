"""Train a LightGBM column model using shuffled samples from each month."""
from pathlib import Path
from tempfile import TemporaryDirectory

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from data_utils import (available_months, fill_features, add_haversine_features,
                      daily_pixels, meteorology, read_month)


# ===== Data paths and settings =====
s5p_folder = Path("inputs/columns")
era_folder = Path("inputs/era")
column_name = "s5p"
path_model = Path("models/column.txt")
n_jobs = 8

# ===== LightGBM parameters =====
sample_frac = 0.08
num_boost_round = 500
params = {
    "objective": "regression",
    "metric": "rmse",
    "learning_rate": 0.1,
    "num_leaves": 64,
    "max_depth": -1,
    "min_data_in_leaf": 50,
    "feature_fraction": 0.8,
    "bagging_fraction": 0.8,
    "bagging_freq": 5,
    "num_threads": n_jobs,
    "verbosity": -1,
}


def monthly_samples(year, month):
    """Keep the satellite target separate from the ERA5 ozone predictor."""
    column = read_month(s5p_folder, year, month, column_name)
    met = meteorology(era_folder, month, year)
    days = []
    for date in column.indexes["time"]:
        frame = daily_pixels(met, column, date)
        days.append(frame.replace([np.inf, -np.inf], np.nan).dropna())
    return pd.concat(days, ignore_index=True).sample(frac=1, random_state=42)


if __name__ == "__main__":
    if path_model.exists():
        raise FileExistsError(path_model)
    path_model.parent.mkdir(parents=True, exist_ok=True)
    # Include the remaining samples in the last batch.
    batches = int(np.ceil(1 / sample_frac))
    model = None
    with TemporaryDirectory(dir=path_model.parent) as temp:
        # Spill shuffled partitions to disk instead of keeping the year in RAM.
        parts = [[] for _ in range(batches)]
        for year, month in available_months(s5p_folder):
            df = monthly_samples(year, month)
            for i in range(batches):
                start = int(i * sample_frac * len(df))
                stop = min(int((i + 1) * sample_frac * len(df)), len(df))
                if start == stop:
                    continue
                part = Path(temp) / f"{year}_{month}_batch{i}.pkl"
                df.iloc[start:stop].copy().to_pickle(part)
                parts[i].append(part)
            print(f"{year}-{month}: {len(df):,} valid rows", flush=True)
            del df

        # ===== Continue training from the previous batch =====
        for i, paths in enumerate(parts, 1):
            if not paths:
                continue
            df = add_haversine_features(pd.concat([pd.read_pickle(p) for p in paths],
                                                  ignore_index=True))
            if len(df) < 2:
                raise ValueError("Insufficient pixels for a train/validation split")
            X_train, X_val, y_train, y_val = train_test_split(
                df[fill_features], df["s5p"], test_size=0.1, random_state=42
            )
            train_set = lgb.Dataset(X_train, label=y_train)
            valid_set = lgb.Dataset(X_val, label=y_val, reference=train_set)
            model = lgb.train(params, train_set, num_boost_round=num_boost_round,
                              valid_sets=[train_set, valid_set], valid_names=["train", "valid"],
                              callbacks=[lgb.log_evaluation(50), lgb.early_stopping(50, verbose=False)],
                              init_model=model)
            print(f"Batch {i}/{batches}: n={len(df):,}, validation RMSE="
                  f"{model.best_score['valid']['rmse']:.6g}", flush=True)
            del df, train_set, valid_set, X_train, X_val, y_train, y_val
    if model is None:
        raise ValueError("No complete satellite training rows")
    model.save_model(str(path_model))
    print(f"Saved column model: {path_model}")
