"""Conditional PFT14 C3 diagnostics using archived weather and daily states only."""

import argparse
import json
import sqlite3
import sys
from contextlib import closing
from pathlib import Path
from time import perf_counter

from .canopy_cost import capture, daily, prepare
from .paired_cost import pin


def linear(records):
    """readdim2 forcing_read_interpol, the four current and one preceding record."""
    import numpy as np

    weight = np.arange(1, 13) / 12
    return (records[:, :-1, None] + np.diff(records, axis=1)[:, :, None] * weight).reshape(len(records), 48)


def shortwave(values, lon, lat):
    """Single-site vectorization of solar.f90:55-181 and readdim2.f90:1526-1639."""
    import numpy as np

    from jax_orchidee.driver.domain import _fortran_time_zone

    zone = _fortran_time_zone(np.array([[lon]]), gmt=0.0)[0][0]
    julian = np.arange(values.size)[:, None] * 0.25 + (np.arange(12) + 0.5) / 12 * 0.25
    gamma = 2 * np.pi * julian / 365
    dec = (
        0.006918
        - 0.399912 * np.cos(gamma)
        + 0.070257 * np.sin(gamma)
        - 0.006758 * np.cos(2 * gamma)
        + 0.000907 * np.sin(2 * gamma)
        - 0.002697 * np.cos(3 * gamma)
        + 0.00148 * np.sin(3 * gamma)
    )
    et = (
        0.000075
        + 0.001868 * np.cos(gamma)
        - 0.032077 * np.sin(gamma)
        - 0.014615 * np.cos(2 * gamma)
        - 0.04089 * np.sin(2 * gamma)
    ) * 229.18
    hour = (24 * (julian - np.floor(julian)) + (float(zone) - 13)) % 24
    corr = 4 * (lon - ((zone - 1) * 15 - 180))
    local = hour + corr / 60 + et / 60
    local = np.where(local < 0, local + 24, local)
    local = np.where(local > 24, local - 24, local)
    omega = (local - 12) * (-15) * np.pi / 180
    phi = lat * np.pi / 180
    cosine = np.maximum(0, np.sin(dec) * np.sin(phi) + np.cos(dec) * np.cos(phi) * np.cos(omega))
    avg = np.cumsum(cosine, axis=1)[:, -1:] / 12
    sw = np.divide(values.reshape(-1, 1) * cosine, avg, out=np.zeros_like(cosine), where=avg > 0)
    return np.minimum(sw, 2000.0).reshape(-1, 48)


def weather(native, lon, lat, q0, growth0):
    import numpy as np

    from jax_orchidee.sechiba.enerbil import qsat_moisture_qsatcalc

    # Year-local source clock, including the first interval's stored predecessor.
    t, pb, air = [linear(native[:, :, i]) for i in range(3)]
    pb /= 100
    sat = np.asarray(qsat_moisture_qsatcalc(t.ravel(), pb.ravel())).reshape(t.shape)
    # Conditional hypothesis: only the lower bound of enerbil_flux is active.
    lag = np.r_[q0, air.ravel()[:-1]].reshape(t.shape)
    growth = [growth0]
    for temp in t.mean(1):
        growth.append((19 * growth[-1] + temp) / 20)
    sw = shortwave(native[:, 1:, 7], lon, lat)
    return dict(t2m=t, pb=pb, qsatt=sat, swdown=sw, qsurf=lag, temp_growth=np.array(growth[:-1])[:, None] - 273.15), air


def water_cases(entry, mean, edges):
    """Compare diagnostics. Endpoints and averages require archived water data."""
    import numpy as np

    monthly = np.concatenate([np.full(b - a, mean[a:b].mean()) for a, b in zip(edges[:-1], edges[1:], strict=True)])
    return dict(
        unlimited=np.ones_like(mean)[:, None],
        monthly=monthly[:, None],
        start=entry[:-1, None],
        daily=mean[:, None],
        linear=entry[:-1, None] + np.diff(entry)[:, None] * (np.arange(48) / 48),
    )


def phase_cases(entry, mean, light):
    """Same two endpoints and histogram, opposite timing. Diagnostic only.

    The slow daily target averages vegstress, not the humrel that DIFFUCO
    reads. Treat it as a proxy budget only. Fix the first input and permute
    the other 47 inputs. See ROOT_TRANSFER.md for native same-clock evidence.
    """
    import numpy as np

    mass = 48 * mean - entry[1:]
    if not np.all((mass >= -1e-8) & (mass <= 47 + 1e-8)):
        raise ValueError("incompatible daily mean and final water availability")
    rank = np.argsort(np.argsort(light[:, 1:], axis=1, kind="stable"), axis=1)

    def allocate(priority):
        slots = np.clip(mass[:, None] - priority, 0.0, 1.0)
        return np.column_stack((entry[:-1], slots))

    return dict(dim_first=allocate(rank), bright_first=allocate(46 - rank))


def archive_manifest(root, archive):
    from .audit_v6 import MANIFEST, digest, require

    raw = (root / "runtime/outputs/training/pft14-daily-teacher-v6/dataset_manifest.json").read_bytes()
    require(
        digest(raw) == MANIFEST
        and json.loads((archive / "teacher-storage.json").read_bytes())["dataset_manifest_sha256"] == MANIFEST,
        "v6 identity",
    )
    return json.loads(raw)


def archived_year(root, archive, index, year):
    from .audit_v6 import SITES

    m = archive_manifest(root, archive)
    site = SITES[index]
    (row,) = [r for r in m["shards"] if r["landpoint_id"] == site and r["year"] == year]
    return archived_point(root, archive, m, row)


def archived_point(root, archive, m, row):
    from .audit_v6 import extract, forcing_check, read_year, require

    c = m["markov_contract"]
    site, year = row["landpoint_id"], row["year"]
    require(row["spatial_split"] == row["temporal_split"] == "train", "training partition")
    with closing(
        sqlite3.connect((archive / "points" / (site + ".sqlite")).as_uri() + "?mode=ro&immutable=1", uri=True)
    ) as db:
        z = read_year(db, row, m["markov_contract_sha256"])
    d = extract(z, c)
    forcing_check(root, z, c, year)
    require(
        c["native_forcing"]["fields"][:3] == ["Tair", "PSurf", "Qair"] and c["native_forcing"]["split"] == 12, "weather"
    )

    return site, row, c, z, d


def read(root, archive, index, year, frames, *, verify=False):
    return from_archive(root, archived_year(root, archive, index, year), frames, verify=verify)


def from_archive(root, loaded, frames, *, verify=False, include_phase=True):
    import numpy as np

    from jax_orchidee.driver.reference_layout import resolve_paper_landpoint_reference

    from .audit_v6 import DIFF, EDGES, SITES, SLOW, digest, require

    site, row, c, z, d = loaded
    year = row["year"]

    def field(group, key):
        is_state = group == "state_trajectory"
        items = c["state_leaves"] if is_state else c["static_conditions"]["landpoint_static_leaves"]
        (item,) = [k for k in items if k.get("key", k.get("name")) == key]
        if is_state:
            require(item["shape"] in ([1], [1, 2], [1, 2, 1]), key)
            return z[group][:, item["stop"] - 1]
        require(item["shape"] == [1, 1], key)
        return z[group][item["start"]]

    def state(name):
        return field("state_trajectory", name)

    path = resolve_paper_landpoint_reference(root, site).used_run_def
    deck = {
        k.strip(): v.strip()
        for x in path.read_text().splitlines()
        if "=" in x and not x.strip().startswith("#")
        for k, v in [x.split("=", 1)]
    }
    require(float(deck["TAU_T2M_MONTH"]) == 20 and float(deck["STRESS_VCMAX__00014"]) == 1, "paper profile")
    require(c["static_conditions"]["annual_condition_leaves"][0]["name"] == "annual_co2_ppm", "CO2")
    arjv = float(deck["ARJV__00014"])
    vc25 = float(deck["VCMAX25__00014"])
    np.testing.assert_array_equal(d["veget_max"], 1.0)
    cover = state(SLOW + ".veget")[:-1]
    require((cover >= 0).all(), "vegetation gate")
    lon, lat = [field("landpoint_static", k) for k in ("lon", "lat")]
    q = state(DIFF + ".qsurf")
    growth = state(SLOW + ".t2m_month")
    t0 = perf_counter()
    env, air = weather(z["forcing_native"], lon, lat, q[0], growth[0])
    env["veget"] = cover[:, None]
    weather_s = perf_counter() - t0
    if verify:
        from jax_orchidee.driver.domain import _paper_model_step_swdown_from_solarang

        params = dict(split=12, dt_force=21600.0, lon=np.array([[lon]]), lat=np.array([[lat]]))
        slow = np.array(
            [
                _paper_model_step_swdown_from_solarang(
                    z["forcing_native"][k // 48, (k % 48) // 12 + 1, 7], model_tstep=k, **params
                )[0, 0]
                for k in range(365 * 48)
            ]
        ).reshape(365, 48)
        np.testing.assert_allclose(env["swdown"], slow, rtol=0, atol=1e-8)
        warm = []
        for _ in range(7):
            t0 = perf_counter()
            weather(z["forcing_native"], lon, lat, q[0], growth[0])
            warm.append(perf_counter() - t0)
    pair = np.column_stack((d["lai"][:-1], state(SLOW + ".assim_param")[:-1]))
    for key, val in (("ca", z["annual_conditions"][0]), ("arjv", arjv)):
        env[key] = np.full((365, 1), val)
    for key in ("control_inudate", "control_salinity"):
        env[key] = d[key][1:, None]
    water = state(DIFF + ".humrel")
    # Historical column names. "daily" and "monthly" use slow-process
    # vegstress, whereas "start" and "linear" use DIFFUCO humrel endpoints.
    variants = water_cases(water, d["humrel_daily"], EDGES)
    if include_phase:
        variants.update(phase_cases(water, d["humrel_daily"], env["swdown"]))
    checks = dict(
        qsurf_end=float(abs(q[1:] - air[:, -1]).max()),
        growth=float(abs(env["temp_growth"][:, 0] - state(SLOW + ".temp_growth")[:-1]).max()),
    )
    require(checks["growth"] < 1e-9, "growth temperature")
    if site == SITES[2] and year == 1963:
        for k, a in {**env, "humrel": variants["daily"]}.items():
            ref = np.array([r["c3_inputs"][k] for r in frames]).reshape(48)
            checks[k] = float(abs(a[1] - ref).max())
            np.testing.assert_allclose(np.broadcast_to(a[1], (48,)), ref, rtol=0, atol=1e-9, err_msg=k)
        np.testing.assert_allclose(
            pair[1], [frames[0]["c3_inputs"][k][0] for k in ("lai", "vcmax")], rtol=0, atol=1e-11
        )
    info = dict(
        site=site,
        year=year,
        vc25=vc25,
        arjv=arjv,
        lat=lat,
        lon=lon,
        co2=z["annual_conditions"][0],
        checks=checks,
        weather_s=weather_s,
        deck_sha256=digest(path.read_bytes()),
        **{k: v for k, v in row.items() if k.endswith("_sha256")},
    )
    if verify:
        info.update(weather_warm_s=warm, max_shortwave_error=float(abs(slow - env["swdown"]).max()))
    return env, air, variants, pair, d["GPP"], info


def photo(pair, env, template):
    import jax.numpy as jnp

    data, light, area = template
    updates = {k: jnp.broadcast_to(v, (48,)).reshape(data[k].shape) for k, v in env.items()}
    return daily(pair, ({**data, **updates}, light, area))


def expanded(env, water, **overrides):
    import numpy as np

    return {k: np.broadcast_to(a, (len(water), 48)).copy() for k, a in {**env, "humrel": water, **overrides}.items()}


def score(pred, actual, edges):
    import numpy as np

    diff = pred - actual
    month = np.add.reduceat(diff, edges[:-1]) / np.diff(edges)
    return dict(
        bias_pct=100 * diff.sum() / actual.sum(),
        absolute_pct=100 * abs(diff).sum() / actual.sum(),
        max_day=float(abs(diff).max()),
        max_month_daily_mean=float(abs(month).max()),
        worst_day=int(abs(diff).argmax() + 1),
    )


def run(args):
    proc = pin(args.cpu)
    import jax
    import numpy as np

    from .audit_v6 import EDGES, require, write_csv

    require(jax.default_backend() == "cpu" and jax.config.x64_enabled and proc.cpu_affinity() == [args.cpu], "runtime")
    frames, _, _, _, sha = capture(args.root)
    template = prepare(frames)
    calc = jax.jit(jax.vmap(photo, in_axes=(0, 0, None)))
    summaries, records, sources = [], [], []
    for index, year in ((2, 1963), (1, 1990)):
        env, air, variants, pair, gpp, info = read(args.root, args.archive, index, year, frames, verify=args.verify)
        sources.append(info)
        paths = {k: expanded(env, v) for k, v in variants.items()}
        paths["same_clock"] = expanded(env, variants["daily"], qsurf=air)
        paths["start_q"] = expanded(env, variants["daily"], qsurf=env["qsurf"][:, :1])
        paths["mean_q"] = expanded(env, variants["daily"], qsurf=env["qsurf"].mean(1, keepdims=True))
        predictions = {}
        for name, inputs in paths.items():
            t0 = perf_counter()
            parts = []
            for start in range(0, 365, 16):
                ix = np.minimum(start + np.arange(16), 364)
                parts.append(np.asarray(calc(pair[ix], {k: v[ix] for k, v in inputs.items()}, template)))
            y = np.concatenate(parts)[:365]
            require(np.isfinite(y).all(), name)
            if index == 2 and name == "daily":
                np.testing.assert_allclose(y[1], gpp[1], atol=1e-10, rtol=0)
            predictions[name] = y
            summaries.append(
                dict(site=info["site"], year=year, case=name, seconds=perf_counter() - t0, **score(y, gpp, EDGES))
            )
            print(index, name, round(summaries[-1]["absolute_pct"], 5), summaries[-1]["worst_day"], flush=True)
        for i in range(365):
            records.append(
                dict(
                    site=info["site"],
                    year=year,
                    day=i + 1,
                    water=variants["daily"][i, 0],
                    entry=variants["start"][i, 0],
                    actual=gpp[i],
                    **{k: v[i] for k, v in predictions.items()},
                )
            )
    args.output.mkdir(parents=True, exist_ok=False)
    write_csv(args.output / "days.csv", records)
    write_csv(args.output / "summary.csv", summaries)
    meta = dict(
        sources=sources,
        sha256=sha,
        cpu=args.cpu,
        command=sys.argv,
        python=sys.executable,
        jax=jax.__version__,
        numpy=np.__version__,
        peak_mib=proc.memory_info().peak_wset / 2**20,
    )
    (args.output / "run.json").write_text(json.dumps(meta, indent=2), encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "archive", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--cpu", type=int, default=2)
    parser.add_argument("--verify", action="store_true", help="compare all frames with the production shortwave helper")
    run(parser.parse_args())
