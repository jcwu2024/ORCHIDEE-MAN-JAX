"""Seal 1961–62 DIM2 inputs and an unadvanced, no-restart numeric column."""

import json
import traceback
from dataclasses import replace
from time import perf_counter, process_time
from types import SimpleNamespace

import numpy as np

from . import bridge_cold_native as native
from .delivery_capture import prepare, sha, verify
from .fit_horizon import write
from .fit_water import identity, scripts
from .memory_inputs import runtime

# Weather-only seals from the original B15 long training forecasts, seed 43.
WEATHER = {
    "021.0-111.0": "0062b03b217213c02b0de27a5388baf5168dea92f60c623347ba0c6334ded734",
    "189.0-093.0": "30add8e2a0bb16ccd9d165c38ae1809af0e94248f4afafc7ecf8dfc6a2179e12",
    "313.0-079.0": "a61ab07a5b17a5c16a622fa79aeee77d1a8540707e6e7ba3d301c6ef17142c01",
}
OLD = native.BASE / "shared_20261219/long_panel/weather"
SOURCE = ("bridge_cold_column", "bridge_cold_input", "bridge_cold_native", "native_return")


def collect(root, ctx, payload):
    """Use the original cold clock in 1961 and only its accumulated cursor for 1962."""
    import jax

    from jax_orchidee.driver import orchestration as d
    from jax_orchidee.driver.sechiba_boundary import _driver_wind_at_scalar_height

    from . import compact_driver as driver
    from .hybrid_run import check_year, source_year

    aux, parts, years = {}, [], []
    previous = None
    for i, year in enumerate((1961, 1962)):
        if i:
            ctx = driver.rebind(ctx, previous, year)
        verify(not ctx.diffuco_pft14_static_kwargs["ldq_cdrag_from_gcm"], "GCM drag")
        clock = i * 17520
        origin = d._source_clock_setup(ctx).runtime
        verify(int(origin.last_applied_istp) == clock and origin.binding.calendar == "noleap", "entry clock")
        fs = source_year(root, ctx, year, clock)
        days = []
        for day in range(365):
            f = d._paper_compiled_forcing_day(ctx, year=year, start_tstep=48 * day, steps_per_stomate=48)
            verify(f.watchout is None, "unsupported forcing")
            for k in ("salinity", "tide_height"):
                a = aux.setdefault(k, np.asarray(getattr(payload, k)))
                verify(np.all(getattr(f, k) == a), "varying " + k)
            days.append(f._replace(salinity=None, tide_height=None))
        forcing = jax.tree.map(lambda *x: np.stack(x), *days)
        state = SimpleNamespace(tstep=-1, source_clock_runtime=origin)
        d._validate_compiled_source_clock_series(ctx, state, forcing, whole_days=True)
        check_year(forcing, year, fs["co2"])
        fields = {
            k: np.asarray(getattr(forcing, k)).reshape(365, 48) for k in (*driver.Atmosphere._fields, "precip_snow")
        }
        if i == 0:
            raw = d._paper_1961_step_bundle_from_context(ctx, year=year, tstep=0)
            main = d.build_intersurf_first_step_payload(raw, driver_z0_for_wind=999999.0, dt_sechiba=ctx.dt_sechiba)
            for k, v in fields.items():
                if k in ("u", "v"):
                    # The weather archive stores observation-height wind. DIM2 lowers
                    # it first for initialize, then separately for the first main.
                    np.testing.assert_array_equal(v[0, 0], np.asarray(getattr(raw.forcing, k)).item(), err_msg=k)
                    for boundary, z0 in ((payload, 0.1), (main, 999999.0)):
                        wind = _driver_wind_at_scalar_height(
                            v[0, 0], zlev=fields["zlev"][0, 0], zlevuv=fields["zlevuv"][0, 0], z0=z0
                        )
                        np.testing.assert_array_equal(wind, getattr(boundary, k), err_msg=k)
                else:
                    np.testing.assert_array_equal(v[0, 0], np.asarray(getattr(payload, k)).item(), err_msg=k)
        fields.update(istp=np.asarray(forcing.source_clock.istp), new_year=np.arange(365) == 0)
        parts.append(fields)
        end = int(fields["istp"][-1, -1])
        verify(end == clock + 17520, "clock at year end")
        years.append(dict(year=year, days=365, first=clock + 1, last=end, **fs))
        previous = replace(origin, last_applied_istp=np.int64(end))
        print("weather", year, end, fs["co2"], flush=True)
    data = {**aux, **{k: np.concatenate([x[k] for x in parts]) for k in parts[0]}}
    driver.validate(data, [365] * 2, 0)
    return data, years


def load(root, folder, site, *, full):
    """No pickle or physical trajectory can enter either forecast."""
    from . import compact_driver as driver
    from . import compact_package as pkg

    path = folder / "run.json"
    digest = sha(path.read_bytes())
    verify(
        not (folder / "failure.json").exists()
        and json.loads((folder / "complete.json").read_bytes()) == dict(report=digest),
        "cold input receipt",
    )
    r = json.loads(path.read_bytes())
    proof = r["inputs"]
    verify(site in WEATHER and proof["site"] == site and r["physics"] == native.PHYSICS, "input site")
    verify(r["source"] == scripts((*pkg.SOURCES, *SOURCE)), "input source changed")
    start = pkg.rebuild(pkg.read_npz(folder / "start.npz", r["initial"]))
    verify(set(start) == {"site", "column", "params", "seed"} and start["column"].clock == 0, "initial inputs")
    np.testing.assert_array_equal(start["params"], proof["parameter_readback"])
    np.testing.assert_array_equal(start["site"].arjv, proof["arjv"])
    raw = pkg.read_npz(folder / "weather.npz", r["forcing"])
    years = r["years"]
    if full:
        old = root / OLD / site
        report = (old / "run.json").read_bytes()
        verify(sha(report) == WEATHER[site], "prior 48-year weather identity")
        info = json.loads(report)
        origin = info["inputs"]
        verify(
            origin["deck"] == proof["deck"]
            and origin["config"] == proof["config"]
            and origin["physics"] == native.PHYSICS
            and origin["start"]["site"] == site
            and origin["start"]["year"] == 1963
            and origin["start"]["initial_clock"] == 35040
            and info["counts"] == [365] * 48,
            "prior reference weather conditions",
        )
        suffix = pkg.read_npz(old / "atmosphere.npz", info["forcing"])
        verify(set(raw) == set(suffix), "weather field contract")
        for k in raw:
            if k in ("salinity", "tide_height"):
                np.testing.assert_array_equal(raw[k], suffix[k])
            else:
                raw[k] = np.concatenate([raw[k], suffix[k]])
        years = years + info["years"]
    verify(len(years) == (50 if full else 2), "annual weather count")
    days = driver.validate(raw, [365] * len(years), 0)
    np.testing.assert_array_equal(raw["tide_height"], start["site"].tide)
    np.testing.assert_array_equal(raw["qair"][0, 0], start["column"].fast.qsurf)
    np.testing.assert_array_equal(raw["temp_air"][0, 0], start["column"].plant.t2m_month)
    for i, yr in enumerate(years):
        verify(
            yr["year"] == 1961 + i
            and yr["first"] == i * 17520 + 1
            and yr["last"] == (i + 1) * 17520
            and yr["days"] == 365
            and np.all(days.air.ccanopy[i * 365 : (i + 1) * 365] == yr["co2"]),
            "weather alignment",
        )
    return (
        start,
        days,
        dict(
            report=digest,
            initial=r["initial"],
            forcing=r["forcing"],
            suffix=WEATHER[site] if full else None,
            days=len(days.end_clock),
            site=site,
        ),
    )


def run(args):
    t0, c0 = perf_counter(), process_time()
    args.output.mkdir(parents=True, exist_ok=False)
    try:
        proc, ident = runtime(args)
        from jax_orchidee.driver import orchestration as d

        from . import bridge_cold_column as col
        from . import compact_package as pkg
        from .native_return import effective

        proof, deck = native.inputs(args.root, args.site, ident)
        record = identity(args)
        verify(record["physics"] == native.PHYSICS, "physics tree")
        record.update(runtime=ident, inputs=proof, source=scripts((*pkg.SOURCES, *SOURCE)))
        write(args.output / "inputs.json", record)
        _, ctx, _ = prepare(args.root, args.output, dict(proof, year=1961), deck, 1.0)
        ctx = d._paper_native_initialization_context(ctx, year=1961)
        verify(not ctx.first_step_bundle.missing_static_fields, "incomplete site maps")
        record["effective"] = effective(ctx, proof["parameter_readback"], proof["arjv"])
        start, a = col.initialize(ctx, proof)
        record.update(
            initial=pkg.save_npz(args.output / "start.npz", pkg.flatten(start)),
            init_cpu_s=process_time() - c0,
            initial_clock=0,
            first_tair=float(a.temp_air[0]),
            first_qair=float(a.qair[0]),
            seed_gC=float(start["seed"][:12].sum()),
            date0=float(d._source_clock_setup(ctx).runtime.binding.date0),
        )
        print("cold start", record["init_cpu_s"], record["first_tair"], record["seed_gC"], flush=True)
        data, years = collect(args.root, ctx, a)
        record.update(
            years=years,
            forcing=pkg.save_npz(args.output / "weather.npz", data),
            wall_s=perf_counter() - t0,
            cpu_s=process_time() - c0,
            peak_mib=proc.memory_info().peak_wset / 2**20,
        )
        write(args.output / "run.json", record)
        write(args.output / "complete.json", dict(report=sha((args.output / "run.json").read_bytes())))
        check, _, _ = load(args.root, args.output, args.site, full=False)
        got = pkg.flatten(check)
        for k, x in pkg.flatten(start).items():
            np.testing.assert_array_equal(x, got[k], err_msg=k)
        print("admitted", args.site, record["wall_s"], flush=True)
    except Exception:
        write(args.output / "failure.json", dict(trace=traceback.format_exc(), wall_s=perf_counter() - t0))
        raise


if __name__ == "__main__":
    run(native.options())
