"""Apply a fitted LightGBM model only where the satellite column is missing."""
from pathlib import Path

import lightgbm as lgb
import numpy as np
import xarray as xr

from data_utils import (available_months, fill_features, add_haversine_features,
                      daily_pixels, meteorology, read_month)


# ===== Data paths and settings =====
s5p_folder = Path("inputs/columns")
era_folder = Path("inputs/era")
column_name = "s5p"
path_model = Path("models/column.txt")
n_jobs = 8
output_folder = Path("filled")


def fill(frame, model, jobs=8):
    values = frame.s5p.to_numpy(dtype=np.result_type(frame.s5p.dtype, np.float32), copy=True)
    missing = ~np.isfinite(values)
    if missing.any():
        x = add_haversine_features(frame.loc[missing].copy())
        values[missing] = model.predict(x[fill_features], num_threads=jobs, validate_features=True)
    if not np.isfinite(values).all():
        raise ValueError("Non-finite columns after imputation")
    return values, missing


if __name__ == "__main__":
    model = lgb.Booster(model_file=str(path_model))
    if model.feature_name() != fill_features:
        raise ValueError("Column model feature names or order do not match data_utils.py")
    output_folder.mkdir(parents=True, exist_ok=True)
    for year, month in available_months(s5p_folder):
        path = output_folder / f"S5P-{year}-{month}.nc"
        if path.exists():
            raise FileExistsError(path)
        sat = read_month(s5p_folder, year, month, column_name)
        met = meteorology(era_folder, month, year)
        values = np.empty(sat.shape, dtype=np.result_type(sat.dtype, np.float32))
        flags = np.empty(sat.shape, dtype="uint8")
        for i, date in enumerate(sat.indexes["time"]):
            frame = daily_pixels(met, sat, date)
            v, missing = fill(frame, model, n_jobs)
            values[i] = v.reshape(values.shape[1:])
            flags[i] = missing.reshape(flags.shape[1:])
        coords = {dim: sat[dim].values for dim in sat.dims}
        ds = xr.Dataset({"s5p": (sat.dims, values), "gap_filled": (sat.dims, flags)},
                        coords=coords)
        ds.s5p.attrs["units"] = sat.attrs.get("units", "mol m-2")
        ds.gap_filled.attrs["long_name"] = "1 = LightGBM, 0 = original"
        ds.sortby("latitude", ascending=False).sortby("longitude").to_netcdf(
            path, engine="netcdf4", encoding={k: dict(zlib=True, complevel=1) for k in ds.data_vars})
        print(path, "filled pixels:", int(flags.sum()), flush=True)
