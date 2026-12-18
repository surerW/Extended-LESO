"""Map daily surface concentrations with a saved DF21 model."""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import rasterio
import xarray as xr

from data_utils import available_months, path_mask, features, add_haversine_features, meteorology


# ===== Data paths and settings =====
path_model = Path("models/surface.pkl")
era_folder = Path("inputs/era")
s5p_folder = Path("filled")
output_folder = Path("maps")
batch_size = 50000


def mask_grid(path):
    with rasterio.open(path) as src:
        if src.transform.b or src.transform.d or not src.crs or not src.crs.is_geographic:
            raise ValueError("Use a geographic, unrotated mask on the same coordinate system as the inputs")
        x = src.transform.c + (np.arange(src.width) + 0.5) * src.transform.a
        y = src.transform.f + (np.arange(src.height) + 0.5) * src.transform.e
        rows, cols = np.where(src.read(1, masked=True).filled(0) == 1)
    if not len(rows):
        raise ValueError("No grid cells with mask value 1")
    return x, y, rows, cols


def predict_day(model, date, met, sat, grid, batch):
    x, y, rows, cols = grid
    air = met.sel(time=date)
    column = sat.sel(time=date).load()
    predicted = np.full((len(y), len(x)), np.nan, dtype="float32")
    for i in range(0, len(rows), batch):
        r, c = rows[i:i+batch], cols[i:i+batch]
        points = {"latitude": xr.DataArray(y[r], dims="point"),
                  "longitude": xr.DataArray(x[c], dims="point")}
        era = air.interp(**points)
        df = pd.DataFrame({name: era[name].values for name in era.data_vars})
        df["latitude"], df["longitude"] = y[r], x[c]
        df["s5p"] = column.interp(**points).values
        df["doy"], df["year"], df["season"] = date.dayofyear, date.year, (date.month % 12 + 3) // 3
        df = add_haversine_features(df)
        matrix = df[features].to_numpy()
        ok = np.isfinite(matrix).all(axis=1)
        if ok.any():
            predicted[r[ok], c[ok]] = np.asarray(model.predict(matrix[ok])).ravel()
    if not np.isfinite(predicted).any():
        raise ValueError("No valid predictions. Check coordinates and data coverage.")
    return predicted


if __name__ == "__main__":
    grid = mask_grid(path_mask)
    x, y = grid[:2]
    if path_model.suffix.lower() == ".txt":
        raise ValueError("Supply the surface .pkl from train_model.py. LightGBM .txt models fill columns.")
    model = joblib.load(path_model)  # Load only a trusted model.
    if getattr(model, "n_features_", None) != len(features):
        raise ValueError("Expected a DF21 surface model with exactly 20 input features.")
    output_folder.mkdir(parents=True, exist_ok=True)
    for year, month in available_months(s5p_folder):
        met = meteorology(era_folder, month, year)
        with xr.open_dataset(s5p_folder / f"S5P-{year}-{month}.nc") as ds:
            dates = ds.indexes["time"]
            if not dates.normalize().is_unique:
                raise ValueError("Expected a single satellite layer per day.")
            for date in dates:
                path = output_folder / f"surface-{year}-{month}-{date.day}.nc"
                if path.exists():
                    print("Skipping existing file:", path, flush=True)
                    continue
                values = predict_day(model, date, met, ds["s5p"], grid, batch_size)
                result = xr.DataArray(values[None], name="surface",
                                      dims=["time", "latitude", "longitude"],
                                      coords=dict(time=[date], latitude=y, longitude=x),
                                      attrs=dict(units="ug m-3", long_name="Daily surface concentration"))
                result.to_netcdf(path, engine="netcdf4",
                                 encoding={"surface": {"zlib": True, "complevel": 1}})
                print(path, "valid cells:", np.isfinite(values).sum(), flush=True)
