"""Interpolate completed satellite columns and daily ERA5 to monitoring sites."""
import argparse
from pathlib import Path

import pandas as pd
import xarray as xr

from features import meteorology


def prepare_month(year, month, stations, era, filled):
    df = pd.read_csv(stations / f"cnemc-{year}-{month}.csv")
    df = df.rename(columns={"经度": "longitude", "纬度": "latitude"})
    date_cols = [name for name in df if name.isdigit() and len(name) == 8]
    if not date_cols:
        raise ValueError("Station table needs YYYYMMDD columns")
    coords = ["longitude", "latitude"]
    obs = df.melt(id_vars=coords, value_vars=date_cols, var_name="time", value_name="site")
    obs["time"] = pd.to_datetime(obs.time, format="%Y%m%d")
    if not (obs.time.dt.year.eq(year) & obs.time.dt.month.eq(month)).all():
        raise ValueError("Station dates do not match the selected month")
    sites = obs[coords].drop_duplicates()
    pairs = {k: ("points", sites[k].values) for k in coords}
    met = meteorology(era, month, year)
    air = met.interp(**pairs).to_dataframe().reset_index().drop(columns="points")
    with xr.open_dataset(filled / f"S5P-{year}-{month}.nc") as ds:
        sat = ds["s5p"].reset_coords(drop=True).interp(**pairs)
        satellite = sat.to_dataframe().reset_index().drop(columns="points")
    keys = ["time", *coords]
    data = air.merge(satellite, on=keys, validate="one_to_one").merge(obs, on=keys)
    if data.empty or len(data) != len(obs):
        raise ValueError("Station rows lost during merge. Check dates and coordinates.")
    data["doy"], data["year"] = data.time.dt.dayofyear, data.time.dt.year
    data["season"] = (data.time.dt.month % 12 + 3) // 3
    return data.set_index("time").rename_axis(None)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--year", type=int, default=2022)
    p.add_argument("--months", nargs="+", type=int, choices=range(1, 13), default=list(range(1, 13)))
    for key in ("stations", "era", "filled"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--out", type=Path, required=True, help="Output station table (.pkl)")
    args = p.parse_args()
    if len(set(args.months)) != len(args.months):
        p.error("Provide each month once")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.out.exists():
        raise FileExistsError(args.out)
    samples = [prepare_month(args.year, m, args.stations, args.era, args.filled)
               for m in args.months]
    pd.concat(samples).to_pickle(args.out)
    print(args.out)
