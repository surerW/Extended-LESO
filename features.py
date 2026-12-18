"""Shared feature ordering and daily input preparation for both stages."""
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

# The column is the target during gap filling and a predictor at the surface.
SURFACE_FEATURES = [
    "s5p", "cc", "crwc", "o3", "r", "ssr", "ssrd", "t", "u", "v",
    "doy", "year", "season", "longitude", "latitude",
    "inv_sqrt_d_center", "inv_sqrt_d_left", "inv_sqrt_d_right",
    "inv_sqrt_d_top", "inv_sqrt_d_bottom",
]

COLUMN_FEATURES = SURFACE_FEATURES[1:]

lon_min, lon_max = 73, 136
lat_min, lat_max = 5, 54
center = ((lon_min + lon_max) / 2, (lat_min + lat_max) / 2)
reference_points = [
    center,
    (lon_min, center[1]),
    (lon_max, center[1]),
    (center[0], lat_max),
    (center[0], lat_min),
]


def haversine(lon1, lat1, lon2, lat2):
    lon1, lat1, lon2, lat2 = map(np.radians, [lon1, lat1, lon2, lat2])
    a = (
        np.sin((lat2 - lat1) / 2) ** 2
        + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    )
    return 6371.0 * 2 * np.arcsin(np.sqrt(a))


def add_distance_features(data):
    names = SURFACE_FEATURES[-5:]
    lon = data["longitude"].values
    lat = data["latitude"].values
    for name, point in zip(names, reference_points):
        data[name] = 1 / np.sqrt(haversine(lon, lat, point[0], point[1]) + 1e-6)
    return data


def station_samples(path):
    """Read a trusted table of matched satellite, meteorological and site values."""
    cols = SURFACE_FEATURES[:-5] + ["site"]
    data = pd.read_pickle(path)[cols].replace([np.inf, -np.inf], np.nan).dropna()
    return add_distance_features(data.copy())


AIR = ["cc", "crwc", "o3", "r", "t", "u", "v"]
SUN = ["ssr", "ssrd"]


def meteorology(folder, month, year=2022):
    prefix = f"ERA5-{year}-{month}"
    parts = []
    for suffix, keys in [("", AIR), ("-ssr", SUN)]:
        with xr.open_dataset(folder / (prefix + suffix + ".nc")) as src:
            ds = src[keys]
            if "pressure_level" in ds.dims:
                ds = ds.sel(pressure_level=1000)
            parts.append(ds.reset_coords(drop=True).load())
    return xr.merge(parts, join="exact").sortby("time")


def daily_pixels(met, sat, date, single_precision=False):
    # Interpolate ERA5 on the original grid before the float32 coordinate conversion.
    d = met.sel(time=date).interp(latitude=sat.latitude, longitude=sat.longitude)
    y, x = np.meshgrid(sat.latitude.values, sat.longitude.values, indexing="ij")
    frame = pd.DataFrame({k: d[k].transpose("latitude", "longitude").values.ravel()
                          for k in AIR + SUN})
    frame["latitude"], frame["longitude"] = y.ravel(), x.ravel()
    frame["s5p"] = sat.sel(time=date).values.ravel()
    if single_precision:
        frame = frame.astype("float32")
    frame["doy"], frame["year"] = date.dayofyear, date.year
    frame["season"] = (date.month % 12 + 3) // 3
    frame.index = pd.DatetimeIndex(np.repeat(date.to_datetime64(), len(frame)))
    return frame[SURFACE_FEATURES[:-5]]


def read_month(args, month):
    year = args.year
    path = args.satellite
    if path.is_dir():
        path = path / f"S5P-{year}-{month}.nc"
    with xr.open_dataset(path) as src:
        key = args.column
        if key not in src.data_vars:
            raise ValueError(f"{path}: no variable named {key!r}. Set --column to the satellite field.")
        column = src[key].transpose("time", "latitude", "longitude")
        west, east, south, north = args.bounds
        column = column.sel(longitude=(column.longitude >= west) & (column.longitude <= east),
                            latitude=(column.latitude >= south) & (column.latitude <= north))
        if not column.size:
            raise ValueError(f"No satellite cells in the selected bounds for {path}")
        column = column.sel(time=f"{year}-{month:02d}")
        dates = column.indexes["time"]
        if dates.empty or not dates.is_unique or not ((dates.year == year) & (dates.month == month)).all():
            raise ValueError(f"Unexpected dates in {path}")
        return column.sortby("time").load()


def add_column_arguments(parser):
    """Use the same satellite and weather inputs for training and inference."""
    parser.add_argument("--satellite", type=Path, required=True, help="Annual file or monthly directory")
    parser.add_argument("--column", default="s5p", help="Satellite variable name in the input NetCDF")
    parser.add_argument("--era", type=Path, required=True, help="Daily ERA5 files by month")
    parser.add_argument("--model", type=Path, required=True, help="LightGBM text model")
    parser.add_argument("--year", type=int, default=2022)
    parser.add_argument("--months", nargs="+", type=int, choices=range(1, 13), default=list(range(1, 13)))
    parser.add_argument("--bounds", nargs=4, type=float, default=[73, 136, 5, 54],
                        metavar=("WEST", "EAST", "SOUTH", "NORTH"))
    parser.add_argument("--jobs", type=int, default=8)
