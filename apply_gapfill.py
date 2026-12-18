"""Apply a fitted LightGBM model only where the satellite column is missing."""
import argparse
from pathlib import Path

import lightgbm as lgb
import numpy as np
import xarray as xr

from features import (COLUMN_FEATURES, add_column_arguments, add_distance_features,
                      daily_pixels, meteorology, read_month)


def fill(frame, model, jobs=8):
    values = frame.s5p.to_numpy(dtype=np.result_type(frame.s5p.dtype, np.float32), copy=True)
    missing = ~np.isfinite(values)
    if missing.any():
        x = add_distance_features(frame.loc[missing].copy())
        values[missing] = model.predict(x[COLUMN_FEATURES], num_threads=jobs, validate_features=True)
    if not np.isfinite(values).all():
        raise ValueError("Non-finite columns after imputation")
    return values, missing


def process(args):
    model = lgb.Booster(model_file=str(args.model))
    if model.feature_name() != COLUMN_FEATURES:
        raise ValueError("Column model feature names or order do not match features.py")
    args.output.mkdir(parents=True, exist_ok=True)
    for month in args.months:
        path = args.output / f"S5P-{args.year}-{month}.nc"
        if path.exists():
            raise FileExistsError(path)
        sat = read_month(args, month)
        met = meteorology(args.era, month, args.year)
        single = args.satellite.is_file()
        values = np.empty(sat.shape, dtype=np.result_type(sat.dtype, np.float32))
        flags = np.empty(sat.shape, dtype="uint8")
        for i, date in enumerate(sat.indexes["time"]):
            frame = daily_pixels(met, sat, date, single_precision=single)
            v, missing = fill(frame, model, args.jobs)
            values[i] = v.reshape(values.shape[1:])
            flags[i] = missing.reshape(flags.shape[1:])
        coords = {dim: sat[dim].values for dim in sat.dims}
        if single:
            for dim in ("latitude", "longitude"):
                coords[dim] = coords[dim].astype("float32").astype(float)
        ds = xr.Dataset({"s5p": (sat.dims, values), "gap_filled": (sat.dims, flags)},
                        coords=coords)
        ds.s5p.attrs["units"] = sat.attrs.get("units", "mol m-2")
        ds.gap_filled.attrs["long_name"] = "1 = LightGBM, 0 = original"
        ds.sortby("latitude", ascending=False).sortby("longitude").to_netcdf(
            path, engine="netcdf4", encoding={k: dict(zlib=True, complevel=1) for k in ds.data_vars})
        print(path, "filled pixels:", int(flags.sum()), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    add_column_arguments(parser)
    parser.add_argument("--output", type=Path, required=True, help="Output directory")
    args = parser.parse_args()
    if args.jobs < 1 or len(set(args.months)) != len(args.months):
        parser.error("Use positive jobs and distinct months")
    process(args)
