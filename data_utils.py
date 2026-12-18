"""Shared feature ordering and daily input preparation for both stages."""
from functools import lru_cache
from pathlib import Path

import rasterio
import numpy as np
import pandas as pd
import xarray as xr

path_mask = Path("inputs/mask.tif")
study_bounds = None  # Optional (west, east, south, north) in degrees

# The column is the target during gap filling and a predictor at the surface.
features = [
    "s5p", "cc", "crwc", "o3", "r", "ssr", "ssrd", "t", "u", "v",
    "doy", "year", "season", "longitude", "latitude",
    "inv_sqrt_d_center", "inv_sqrt_d_left", "inv_sqrt_d_right",
    "inv_sqrt_d_top", "inv_sqrt_d_bottom",
]

fill_features = features[1:]


@lru_cache(maxsize=1)
def get_bounds():
    """Use the same extent for column processing and all five distance predictors."""
    if study_bounds is None:
        with rasterio.open(path_mask) as src:
            if not src.crs or not src.crs.is_geographic or src.transform.b or src.transform.d:
                raise ValueError("Use an unrotated geographic mask.")
            west, south, east, north = src.bounds
    else:
        west, east, south, north = study_bounds
    if not (west < east and south < north):
        raise ValueError("Check the order of the study bounds.")
    return west, east, south, north


def available_months(source):
    """Find year-month pairs with observations in the supplied NetCDF files."""
    files = sorted(source.glob("S5P-*-*.nc")) if source.is_dir() else [source]
    periods = set()
    for path in files:
        with xr.open_dataset(path) as ds:
            dates = ds.indexes["time"]
            found = {(d.year, d.month) for d in dates}
        if source.is_dir() and any(path.name != f"S5P-{y}-{m}.nc" for y, m in found):
            raise ValueError(f"Expected a monthly file named S5P-YYYY-M.nc matching its dates: {path}")
        periods.update(found)
    if not periods:
        raise ValueError(f"No satellite dates found in {source}")
    return sorted(periods)


def haversine(lon1, lat1, lon2, lat2):
    lon1, lat1, lon2, lat2 = map(np.radians, [lon1, lat1, lon2, lat2])
    a = (
        np.sin((lat2 - lat1) / 2) ** 2
        + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    )
    return 6371.0 * 2 * np.arcsin(np.sqrt(a))


def add_haversine_features(data):
    west, east, south, north = get_bounds()
    x, y = (west + east) / 2, (south + north) / 2
    reference_points = [(x, y), (west, y), (east, y), (x, north), (x, south)]
    names = features[-5:]
    lon = data["longitude"].values
    lat = data["latitude"].values
    for name, point in zip(names, reference_points):
        data[name] = 1 / np.sqrt(haversine(lon, lat, point[0], point[1]) + 1e-6)
    return data


def station_samples(path):
    """Read a trusted table of matched satellite, meteorological and site values."""
    cols = features[:-5] + ["site"]
    data = pd.read_pickle(path)
    if "time" in data.columns:
        data = data.set_index("time")
        data.index = pd.to_datetime(data.index.astype(str), errors="raise")
    data = data[cols].replace([np.inf, -np.inf], np.nan).dropna()
    return add_haversine_features(data.copy())


AIR = ["cc", "crwc", "o3", "r", "t", "u", "v"]
SUN = ["ssr", "ssrd"]


def meteorology(folder, month, year):
    prefix = f"ERA5-{year}-{month}"
    parts = []
    for suffix, keys in [("", AIR), ("-ssr", SUN)]:
        with xr.open_dataset(folder / (prefix + suffix + ".nc")) as src:
            ds = src[keys]
            if "pressure_level" in ds.dims:
                ds = ds.sel(pressure_level=1000)
            parts.append(ds.reset_coords(drop=True).load())
    return xr.merge(parts, join="exact").sortby("time")


def daily_pixels(met, sat, date):
    # Interpolate ERA5 onto the satellite grid without rounding its coordinates.
    d = met.sel(time=date).interp(latitude=sat.latitude, longitude=sat.longitude)
    y, x = np.meshgrid(sat.latitude.values, sat.longitude.values, indexing="ij")
    frame = pd.DataFrame({k: d[k].transpose("latitude", "longitude").values.ravel()
                          for k in AIR + SUN})
    frame["latitude"], frame["longitude"] = y.ravel(), x.ravel()
    frame["s5p"] = sat.sel(time=date).values.ravel()
    frame["doy"], frame["year"] = date.dayofyear, date.year
    frame["season"] = (date.month % 12 + 3) // 3
    frame.index = pd.DatetimeIndex(np.repeat(date.to_datetime64(), len(frame)))
    return frame[features[:-5]]


def read_month(s5p_folder, year, month, column_name):
    path = s5p_folder
    if path.is_dir():
        path = path / f"S5P-{year}-{month}.nc"
    with xr.open_dataset(path) as src:
        key = column_name
        if key not in src.data_vars:
            raise ValueError(f"{path}: no variable named {key!r}. Set column_name to the satellite field.")
        column = src[key].transpose("time", "latitude", "longitude")
        west, east, south, north = get_bounds()
        column = column.sel(longitude=(column.longitude >= west) & (column.longitude <= east),
                            latitude=(column.latitude >= south) & (column.latitude <= north))
        if not column.size:
            raise ValueError(f"No satellite cells in the selected bounds for {path}")
        column = column.sel(time=f"{year}-{month:02d}")
        dates = column.indexes["time"]
        if dates.empty or not dates.normalize().is_unique or not ((dates.year == year) & (dates.month == month)).all():
            raise ValueError(f"Unexpected dates in {path}")
        return column.sortby("time").load()
