"""Train a LightGBM column model using shuffled samples from each month."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from features import (COLUMN_FEATURES, add_column_arguments, add_distance_features,
                      daily_pixels, meteorology, read_month)


def monthly_samples(args, month):
    """Keep the satellite target separate from the ERA5 ozone predictor."""
    year = args.year
    column = read_month(args, month)
    met = meteorology(args.era, month, year)
    days = []
    for date in column.indexes["time"]:
        frame = daily_pixels(met, column, date, single_precision=not args.satellite.is_dir())
        days.append(frame.replace([np.inf, -np.inf], np.nan).dropna())
    return pd.concat(days, ignore_index=True).sample(frac=1, random_state=42)


def train(args):
    if args.model.exists():
        raise FileExistsError(args.model)
    args.model.parent.mkdir(parents=True, exist_ok=True)
    params = dict(objective="regression", metric="rmse", learning_rate=0.1,
                  num_leaves=64, max_depth=-1, min_data_in_leaf=50,
                  feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=5,
                  num_threads=args.jobs, verbosity=-1)
    # Twelve 8% blocks followed by a final block containing the remaining rows.
    batches = 13
    model = None
    with TemporaryDirectory(dir=args.model.parent) as temp:
        # Spill shuffled partitions to disk instead of keeping the year in RAM.
        parts = [[] for _ in range(batches)]
        for month in args.months:
            df = monthly_samples(args, month)
            for i in range(batches):
                start = int(i * 0.08 * len(df))
                stop = min(int((i + 1) * 0.08 * len(df)), len(df))
                if start == stop:
                    continue
                part = Path(temp) / f"month{month}_batch{i}.pkl"
                df.iloc[start:stop].copy().to_pickle(part)
                parts[i].append(part)
            print(f"Month {month}: {len(df):,} valid rows", flush=True)
            del df

        for i, paths in enumerate(parts, 1):
            if not paths:
                continue
            df = add_distance_features(pd.concat([pd.read_pickle(p) for p in paths],
                                                  ignore_index=True))
            if len(df) < 2:
                raise ValueError("Insufficient pixels for a train/validation split")
            x, xv, y, yv = train_test_split(df[COLUMN_FEATURES], df.s5p, test_size=0.1,
                                            random_state=42)
            train_set = lgb.Dataset(x, label=y)
            valid_set = lgb.Dataset(xv, label=yv, reference=train_set)
            model = lgb.train(params, train_set, num_boost_round=args.rounds,
                              valid_sets=[train_set, valid_set], valid_names=["train", "valid"],
                              callbacks=[lgb.log_evaluation(50), lgb.early_stopping(50, verbose=False)],
                              init_model=model)
            print(f"Batch {i}/{batches}: n={len(df):,}, validation RMSE="
                  f"{model.best_score['valid']['rmse']:.6g}", flush=True)
            del df, train_set, valid_set, x, xv, y, yv
    if model is None:
        raise ValueError("No complete satellite training rows")
    model.save_model(str(args.model))
    print(f"Saved column model: {args.model}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    add_column_arguments(p)
    p.add_argument("--rounds", type=int, default=500, help="Maximum trees added per batch")
    args = p.parse_args()
    if args.rounds < 1 or args.jobs < 1 or len(set(args.months)) != len(args.months):
        p.error("Use positive rounds and jobs and distinct months")
    train(args)
