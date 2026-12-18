"""Train and save a national daily Deep Forest model with a 95/5 sample split."""
import argparse
from pathlib import Path

import joblib
import numpy as np
from deepforest import CascadeForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

from features import SURFACE_FEATURES, station_samples


def train(path, model_path):
    model_path.parent.mkdir(parents=True, exist_ok=True)
    if model_path.exists():
        raise FileExistsError(f"Use a fresh output directory: {model_path}")
    data = station_samples(path)
    X = data[SURFACE_FEATURES].values
    y = data["site"].values
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, train_size=0.95, test_size=0.05, random_state=42
    )
    model = CascadeForestRegressor(n_jobs=-1)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    mse = mean_squared_error(y_test, y_pred)
    print("Holdout", "MSE:", mse, "RMSE:", np.sqrt(mse),
          "R2:", r2_score(y_test, y_pred))
    joblib.dump(model, model_path)
    print("Saved", model_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="Matched station table (.pkl)")
    parser.add_argument("--model", type=Path, required=True, help="Output surface model (.pkl)")
    args = parser.parse_args()
    train(args.data, args.model)
