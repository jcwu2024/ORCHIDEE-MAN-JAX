"""Recheck only the flagged D9 training inputs. No physical targets, model states or model runs."""

import csv
import subprocess

import numpy as np
from scipy.io import netcdf_file

from research.monthly_coarse_graining import archive_panel, multisoil_input, teacher50_store
from research.monthly_coarse_graining.delivery_capture import sha, verify

from .. import experiment
from . import source


def first_air(air, year):
    """D9 atlas_weather.expand 46–53. DIM2 starts the first interpolation from record 4."""
    verify(air.shape == (1460,) and np.isfinite(air).all() and np.min(air) > 0, "temperatures")
    if air.min() > 273.15:
        return None
    now = np.arange(17520) // 12
    prior = np.where(now == 0, 3, now - 1)
    frac = (np.arange(17520) % 12 + 1) / 12.0
    values = (air[now] - air[prior]) * frac + air[prior]
    pos = int(np.flatnonzero(values <= 273.15)[0])
    return event(year, pos, float(values[pos]))


def event(year, pos, value):
    return dict(year=year, day=pos // 48 + 1, step=pos % 48 + 1, clock=(year - 1961) * 17520 + pos + 1, value=value)


def first_snow(snow, year):
    """First positive forcing step is the start of the 6h bin for every allowed spread (1..12).

    Value is the source flux, not depth and not interpolated mass.
    """
    verify(snow.shape == (1460,) and np.isfinite(snow).all() and np.min(snow) >= 0, "snowfall")
    hits = np.flatnonzero(snow > 0)
    if len(hits):
        i = int(hits[0])
        return event(year, i * 12, float(snow[i]))
    return None


def samples(path, lon, lat):
    jj, ii = (89 - lat) // 2, (179 + lon) // 2
    # Classic CDF. Advanced indexing selects pairs, never the rectangular product
    # of longitudes and latitudes. Do not materialize a geographic grid.
    with netcdf_file(path, mode="r", mmap=True) as ds:
        for name, v in (("nav_lon", lon), ("nav_lat", lat)):
            np.testing.assert_array_equal(ds.variables[name].data[jj, ii], v)
        out = []
        for name in ("Tair", "Snowf"):
            var = ds.variables[name]
            verify(
                var.shape == (1460, 90, 180) and not hasattr(var, "scale_factor") and not hasattr(var, "add_offset"),
                name,
            )
            values = var.data[:, jj, ii].astype(np.float64, copy=True)
            verify(values.shape == (1460, len(lat)) and np.isfinite(values).all() and np.max(abs(values)) < 1e5, name)
            out.append(values)
            del var
    return out


def run(args, record):
    db = source.Snapshot(args.root, record)
    raw = subprocess.check_output(
        ["git", "show", source.D9 + ":research/monthly_coarse_graining/MULTISOIL_ROSTER.tsv"], cwd=source.ROOT
    )
    static = {r["site"]: r for r in csv.DictReader(raw.decode().splitlines(), delimiter="\t") if r["site"] in db.train}
    verify(static.keys() == db.train.keys(), "training metadata")
    sites = []
    for s, r in db.train.items():
        x = static[s]
        verify(
            x["cold_or_snow_1961"] == r["cold_or_snow_1961"]
            and x["cold_or_snow_1996"] == r["warn15"]
            and all(x[k] == r[k] for k in ("latitude", "longitude", "njsc")),
            "D9 static fields",
        )
        if "1" in (r["cold_or_snow_1961"], r["warn15"]):
            sites.append(s)
    record.update(static=sha(raw), sites={s: dict(first_air=None, first_snow=None) for s in sites}, samples={})
    lon, lat = (np.array([int(db.train[s][k]) for s in sites]) for k in ("longitude", "latitude"))
    years, record["files"] = multisoil_input.checked_files(args.root)
    for y in teacher50_store.YEARS:
        path = args.root / f"data/forcing/cruncep_twodeg_{y}.nc"
        air, snow = samples(path, lon, lat)
        archive_panel.stable_file(path, years[str(y)])
        record["samples"][str(y)] = sha(air.tobytes() + snow.tobytes())
        period = "early" if y <= 1995 else "late"
        for i, s in enumerate(sites):
            x = record["sites"][s]
            x["first_air"] = x["first_air"] or first_air(air[:, i], y)
            x["first_snow"] = x["first_snow"] or first_snow(snow[:, i], y)
            r = x.setdefault(period, dict(min_air_K=1e5, peak_snow_flux=0.0))
            r["min_air_K"] = min(r["min_air_K"], float(air[:, i].min()))
            r["peak_snow_flux"] = max(r["peak_snow_flux"], float(snow[:, i].max()))
    for s, x in record["sites"].items():
        for a, k in (("early", "1961"), ("late", "1996")):
            verify(
                round(x[a]["min_air_K"], 6) == float(static[s]["tmin_K_" + k])
                and (x[a]["peak_snow_flux"] > 0) == bool(int(static[s]["snow_" + k])),
                "static window",
            )
        verify(x["first_air"] or x["first_snow"], "unexplained warning")
        x["first"] = min((v for v in (x["first_air"], x["first_snow"]) if v), key=lambda v: v["clock"])
        print(s, x["first_air"] and x["first_air"]["clock"], x["first_snow"] and x["first_snow"]["clock"])
    db.finish()


if __name__ == "__main__":
    experiment.execute(run)
