"""Conditioned replay of the daily PFT14 carbon boundary on physical labels."""

import argparse
import os
from pathlib import Path
from time import perf_counter, process_time
from typing import NamedTuple

import numpy as np

from . import compact_package as package
from .compact_run import ENV, OBS, PARAMS, compile_checked, execute, interval
from .daily_fit import labels
from .daily_labels import ARMS
from .delivery_capture import verify
from .fit_horizon import write
from .fit_water import identity, scripts
from .memory_inputs import runtime

TOLERANCE = 1e-8
SITES = ("109", "359")
DAYS = 3 * 365
BOUNDARY = ("humrel", "qsurf", "growth", "stempdiag", "shumdiag")
DAWN = ("lai", "veget", "vcmax", "temp_growth")
SOURCES = ("daily_replay", "daily_reduced", "daily_boundary", "daily_canopy", "daily_fit", "daily_labels")


class State(NamedTuple):
    plant: object
    inundation: object
    clock: object


def boundary(z):
    """Select only archived entry h/q and end-of-step carbon forcing fields."""
    from .daily_boundary import Fields

    return Fields(*(z[k] for k in BOUNDARY))


def replay(site, state, params, days, fields):
    """Independent daily carbon and inundation trajectory, with prescribed physical boundaries."""
    import jax

    from .daily_reduced import living, opening

    initial = State(state.plant, state.inundation, state.clock)

    def step(old, inputs):
        day, f = inputs
        opened = opening(site, old, day)
        plant, record, x = living(site, opened, params, day, f)
        updated = State(plant, opened.inundation, day.end_clock)
        dawn = {k: getattr(opened.plant, k) for k in DAWN}
        return updated, (plant.carbon, record, x, dawn)

    return jax.lax.scan(step, initial, (days, fields))


def readback(daily):
    stock, record, canopy, dawn = daily
    return dict(
        **{f"carbon.{k}": v for k, v in record.carbon._asdict().items()},
        carbon=stock,
        obs=record.obs,
        clock=record.clock,
        inundation=record.inundation,
        gpp=canopy.gpp,
        gsmean=canopy.gsmean,
        active=canopy.assimilate,
        **dawn,
    )


def discrepancy(actual, expected):
    """Check the entire series; retain the worst entry and source magnitude."""
    a, b = np.asarray(actual), np.asarray(expected)
    verify(a.shape == b.shape and a.dtype.kind == b.dtype.kind, "readback shape and type")
    verify(np.isfinite(a).all() and np.isfinite(b).all(), "finite readback")
    if a.dtype.kind in "biu":
        misses = int(np.count_nonzero(a != b))
        return dict(exact=misses == 0, mismatches=misses)
    delta = np.abs(a - b)
    worst_index = np.unravel_index(int(delta.argmax()), delta.shape)
    maximum = float(delta[worst_index])
    denominator = np.linalg.norm(b)
    return dict(
        max_abs=maximum,
        pass_abs=maximum <= TOLERANCE,
        count_over_abs=int((delta > TOLERANCE).sum()),
        relative_l2=float(np.linalg.norm(delta) / denominator) if denominator else None,
        worst_index=tuple(map(int, worst_index)),
        replay=float(a[worst_index]),
        source=float(b[worst_index]),
    )


def compare(fields, source):
    n = len(source["clock"])
    verify(fields["carbon"].shape == (n, 21) and fields["obs"].shape == (n, 6), "daily carbon shape")
    for k in ("gpp", "gsmean", "active"):
        verify(fields[k].shape == (n, 48), k)
    checks = {k: discrepancy(v, source[k]) for k, v in fields.items()}
    checks["zero_gpp_days"] = discrepancy(fields["obs"][:, 0] == 0.0, source["obs"][:, 0] == 0.0)
    checks["zero_gpp_steps"] = discrepancy(fields["gpp"] == 0.0, source["gpp"] == 0.0)
    checks["zero_gsmean_steps"] = discrepancy(fields["gsmean"] == 0.0, source["gsmean"] == 0.0)
    failed = [k for k, v in checks.items() if not v.get("pass_abs", v.get("exact"))]
    max_carbon = np.max(np.abs(fields["carbon"] - source["carbon"]), axis=0)
    max_obs = np.max(np.abs(fields["obs"] - source["obs"]), axis=0)
    return dict(
        checks=checks, failed=failed, carbon_axes=max_carbon.tolist(), obs_axes=dict(zip(OBS, max_obs.tolist()))
    )


def summarize(fields, source, years, new_year):
    """Per-year daily control seams and physical/replayed observation summaries."""
    start = np.flatnonzero(new_year)
    stop = np.r_[start[1:], len(new_year)]
    verify(len(start) == len(years) and start[0] == 0, "annual boundaries")
    rows = []
    for i, j, year in zip(start, stop, years, strict=True):
        indices = slice(i, j)

        def metrics(z):
            a = z["obs"][indices]
            return dict(
                sums={OBS[k]: float(a[:, k].sum()) for k in (0, 1, 4, 5)},
                endpoint={OBS[k]: float(a[-1, k]) for k in (2, 3)},
                zero_gpp_days=int((a[:, 0] == 0).sum()),
                active_steps=int(z["active"][indices].sum()),
                inundation=float(z["inundation"][i]),
            )

        rows.append(
            dict(
                year=int(year),
                clock=int(fields["clock"][i]),
                days=int(j - i),
                replay=metrics(fields),
                source=metrics(source),
            )
        )
    return rows


def closure(fields, initial):
    stock = fields["carbon"][:, :12].sum(axis=1)
    np.testing.assert_allclose(stock, fields["carbon.live_carbon"], rtol=0.0, atol=TOLERANCE)
    a = fields["obs"]
    delta = np.diff(np.r_[initial.plant.carbon[:12].sum(), stock])
    metrics = dict(
        live_gC=float(np.abs(delta - a[:, 1] + fields["carbon.death"] + fields["carbon.turnover"]).max()),
        npp_gC=float(np.abs(a[:, 0] - a[:, 4] - a[:, 5] - a[:, 1]).max()),
        gpp_gC=float(np.abs(a[:, 0] - fields["gpp"].sum(axis=1)).max()),
    )
    verify(fields["carbon.valid"].all() and all(v <= TOLERANCE for v in metrics.values()), "replayed carbon closure")
    return metrics


def run(args):
    t, c = perf_counter(), process_time()
    proc, ident = runtime(args)
    import jax

    verify(proc.cpu_affinity() == [12] and os.getenv("PJRT_NPROC") == "1", "CPU12 PJRT_NPROC=1")
    record = dict(
        **identity(args),
        runtime=ident,
        environment={k: os.getenv(k) for k in ENV},
        source=scripts(SOURCES),
        boundary=BOUNDARY,
        atol=TOLERANCE,
        obs=OBS,
        parameter_axes=PARAMS,
        records={},
    )
    dest = args.output
    dest.mkdir(exist_ok=False, parents=True)
    failures = []
    for code in SITES:
        folder = dest / code
        folder.mkdir()
        site, origin, met = package.load(args.cases / code, ident, record["physics"])
        static, initial, base, days, _, _ = site
        days = interval(days, int(initial.clock), 0, DAYS)
        years = [entry["year"] for entry in met["years"][:3]]
        static, initial, base, days = jax.block_until_ready(jax.device_put((static, initial, base, days)))
        state = State(initial.plant, initial.inundation, initial.clock)
        info = dict(case=origin["case"], initial=origin["initial"], forcing=origin["forcing"], arms={})
        record["records"][code] = info
        exe = None
        for name, multipliers in ARMS.items():
            z, receipt = labels(args.targets / code, origin, name, days)
            parameters = np.asarray(base) * np.asarray(multipliers)
            np.testing.assert_array_equal(parameters, receipt["parameters"])
            f = jax.device_put(boundary(z))
            params = jax.device_put(parameters)
            if exe is None:
                exe, info["build"] = compile_checked(replay, static, state, params, days, f)
            (end, daily), timing = execute(exe, static, state, params, days, f)
            end, daily = jax.device_get((end, daily))
            fields = readback(daily)
            np.testing.assert_array_equal(fields["carbon"][-1], end.plant.carbon)
            np.testing.assert_array_equal(fields["clock"][-1], end.clock)
            np.testing.assert_array_equal(fields["inundation"][-1], end.inundation)
            result = compare(fields, z)
            failures.extend(f"{code}/{name}/{k}" for k in result["failed"])
            result["closure"] = closure(fields, initial)
            result["annual"] = summarize(fields, z, years, np.asarray(days.new_year))
            result["timing"] = timing
            result["origin"] = receipt
            result["replay"] = package.save_npz(
                folder / (name + ".npz"), fields | {"new_year": np.asarray(days.new_year)}
            )
            info["arms"][name] = result
            record.update(
                peak_mib=proc.memory_info().peak_wset / 2**20,
                cpu_s=process_time() - c,
                wall_s=perf_counter() - t,
                failed=failures,
            )
            verify(record["peak_mib"] < 1.8 * 1024, "1.8 GiB replay limit")
            write(dest / "run.json", record)
            print(code, name, result["failed"], result["checks"]["gsmean"], record["peak_mib"], flush=True)
            del z, f, daily, fields, end
    verify(scripts(SOURCES) == record["source"], "source changed during replay")
    verify(not failures, ("source discrepancy", failures))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "cache", "cases", "targets", "output"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--cpu", type=int, default=12)
    run(p.parse_args())
