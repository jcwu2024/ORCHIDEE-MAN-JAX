"""D9: exact, batched DIM2 expansion for the single-land-point, no-leap CRUNCEP branch.

Fortran src_driver/dim2_driver.f90 293–310 and 802–848, readdim2.f90
forcing_read_interpol 1450–1661 and forcing_landind 1899–1968. The same solar.f90
solarang 55–181 and time_zone 201–268 are evaluated by the existing JAX port's
host routines. Only the meteorological sample axis is vectorized. No ecosystem state.
"""

from dataclasses import replace
from time import perf_counter, process_time

import numpy as np

from . import archive_panel, bridge_cold_column, compact_driver, hybrid_run, native_return
from . import atlas_plan as plan
from . import compact_package as pkg
from . import multisoil_common as common
from . import multisoil_input as inputs
from . import teacher50_source as source
from . import teacher50_store as store
from .delivery_capture import prepare, sha, verify

SOURCES = (*inputs.SOURCES, "atlas_weather", "atlas_plan", "hybrid_run")
DAYS = (0, 91, 182, 273, 364)


def sun(lon, lat, i=0, j=0):
    from jax_orchidee.driver import domain as dm

    where = dict(lon_key=dm._array_tuple_key(lon), lat_key=dm._array_tuple_key(lat), split=12, dt_force=21600.0)
    out = np.empty((2, 17520), np.float64)
    for t in range(17520):
        instant, mean = dm._paper_model_step_solarang_terms_cached(model_tstep=t, **where)
        out[0, t], out[1, t] = instant[i, j], mean[i, j]
    return out


def expand(raw, solar, co2, clock, spread):
    """domain._forcing_model_step_from_cached_point and orchestration._paper_compiled_forcing_day."""
    verify(
        set(raw) == {*source.RAW, "Height_Lev1", "Height_Levuv"}
        and all(x.shape == (365, 4) and x.dtype == np.float64 and np.isfinite(x).all() for x in raw.values()),
        "raw schema",
    )
    verify(1 <= spread <= 12 and clock % 17520 == 0 and solar.shape == (2, 17520), "unsupported time frame")
    step = np.arange(17520)
    now = step // 12
    prior = np.where(now == 0, 3, now - 1)
    frac = (step % 12 + 1) / 12.0

    def linear(name):
        x = raw[name].ravel()
        return (x[now] - x[prior]) * frac + x[prior]

    def rain(name):
        return np.where(step % 12 < spread, raw[name].ravel()[now] * (12.0 / spread), 0.0) * 1800.0

    instant, mean = solar
    sw = np.divide(raw["SWdown"].ravel()[now] * instant, mean, out=np.zeros_like(mean), where=mean > 0.0)
    fields = dict(
        zlev=raw["Height_Lev1"].ravel()[now],
        zlevuv=raw["Height_Levuv"].ravel()[now],
        u=linear("Wind_N"),
        v=linear("Wind_E"),
        qair=linear("Qair"),
        temp_air=linear("Tair"),
        pb=linear("PSurf") / 100.0,
        precip_rain=rain("Rainf"),
        precip_snow=rain("Snowf"),
        swdown=np.where(sw > 2000.0, 2000.0, sw),
        lwdown=linear("LWdown"),
        ccanopy=np.full(17520, float(co2)),
        istp=clock + 1 + step,
    )
    return {**{k: v.reshape(365, 48) for k, v in fields.items()}, "new_year": np.arange(365) == 0}


def equal(a, b, msg):
    a, b = np.asarray(a), np.asarray(b)
    verify(a.dtype == b.dtype and a.size == b.size and a.tobytes() == b.tobytes(), msg)


def checked_days(ctx, year, data, static, co2, payload):
    from jax_orchidee.driver import orchestration as d
    from jax_orchidee.driver.sechiba_boundary import _driver_wind_at_scalar_height

    for day in DAYS:
        f = d._paper_compiled_forcing_day(ctx, year=year, start_tstep=day * 48, steps_per_stomate=48)
        verify(f.watchout is None, "watchout")
        hybrid_run.check_year(f, year, co2)
        equal(f.source_clock.istp, data["istp"][day], "clock")
        equal(
            f.source_clock.local_tstep,
            np.arange(day * 48, (day + 1) * 48, dtype=f.source_clock.local_tstep.dtype),
            "local step",
        )
        for k in archive_panel.FIRST_FIELDS:
            v = np.asarray(getattr(f, k))
            if k in source.STATIC:
                equal(v, np.repeat(static[k][None], 48, axis=0), "static " + k)
            else:
                equal(v, data[k][day], f"forcing {k} {year} {day}")
        if day == 0:
            hashes = {k: sha(np.ascontiguousarray(getattr(f, k)).tobytes()) for k in archive_panel.FIRST_FIELDS}
    if year == 1961:
        raw = d._paper_1961_step_bundle_from_context(ctx, year=year, tstep=0)
        main = d.build_intersurf_first_step_payload(raw, driver_z0_for_wind=999999.0, dt_sechiba=ctx.dt_sechiba)
        for k in (*compact_driver.Atmosphere._fields, "precip_snow"):
            x = data[k][0, 0]
            if k in ("u", "v"):
                np.testing.assert_array_equal(x, np.asarray(getattr(raw.forcing, k)).item())
                for boundary, z0 in ((payload, 0.1), (main, 999999.0)):
                    wind = _driver_wind_at_scalar_height(x, zlev=data["zlev"][0, 0], zlevuv=data["zlevuv"][0, 0], z0=z0)
                    np.testing.assert_array_equal(wind, getattr(boundary, k))
            else:
                np.testing.assert_array_equal(x, np.asarray(getattr(payload, k)).item())
    return hashes


def weather(ctx, payload, records):
    from jax_orchidee.driver import orchestration as d
    from jax_orchidee.driver.domain import read_annual_co2

    grid = ctx.first_step_bundle.domain
    verify(grid.nbindex == 1, "one land point")
    i, j = divmod(int(grid.kindex[0]) - 1, int(grid.iim))
    solar = sun(grid.lon, grid.lat, j, i)
    static = {k: np.asarray(getattr(payload, k)) for k in source.STATIC}
    previous = None
    for year in store.YEARS:
        if year != 1961:
            ctx = compact_driver.rebind(ctx, previous, year)
        setup = d._source_clock_setup(ctx)
        origin = setup.runtime
        clock = (year - 1961) * 17520
        verify(
            int(origin.last_applied_istp) == clock
            and origin.binding.calendar == "noleap"
            and setup.forcing_year == year
            and not ctx.hydrol_tides
            and not ctx.diffuco_pft14_static_kwargs["ldq_cdrag_from_gcm"],
            "annual handoff",
        )
        verify(
            ctx.dt_sechiba == 1800
            and ctx.forcing_split == 12
            and all(d._paper_forcing_model_tstep(ctx, year=year, tstep=t) == t for t in (0, 11, 12, 17519)),
            "unsupported forcing offset",
        )
        kw = d.paper_forcing_read_kwargs(
            ctx.first_step_bundle.forcing,
            dt_sechiba=ctx.dt_sechiba,
            split=ctx.forcing_split,
            nb_spread=ctx.forcing_nb_spread,
            run_def_values=ctx.run_def_values,
        )
        verify(kw["split"] == 12 and not kw.get("netrad_cons", False), "non-paper spreading")
        co2 = float(read_annual_co2(ctx.config_path, year))
        raw = source.raw_year(ctx, year, records)
        data = expand(raw, solar, co2, clock, int(kw["nb_spread"]))
        hashes = checked_days(ctx, year, data, static, co2, payload)
        rec = records[str(year)]
        entry = dict(
            year=year,
            days=365,
            first=clock + 1,
            last=clock + 17520,
            forcing_path=rec["path"],
            forcing_sha256=rec["sha256"],
            co2=co2,
            first_forcing=hashes,
        )
        previous = replace(origin, last_applied_istp=np.int64(clock + 17520))
        yield entry, raw, {**static, **data}


def produce(args, report):
    from jax_orchidee.driver import orchestration as d

    records, report["files"] = inputs.checked_files(args.root)
    proof, deck = common.paper(args.root, args.site)
    verify(proof["config"] == plan.meta.CONFIG, "config")
    report.update(paper=proof, fields=list(source.RAW), path="D9-annual-vector", checked_days=DAYS)
    before = perf_counter(), process_time()
    _, ctx, report["checks"] = prepare(args.root, args.output, proof, deck, 1.0)
    ctx = d._paper_native_initialization_context(ctx, year=1961)
    verify(not ctx.first_step_bundle.missing_static_fields, "incomplete static fields")
    report["effective"] = native_return.effective(ctx, proof["parameter_readback"], proof["arjv"])
    start, payload = bridge_cold_column.initialize(ctx, proof, admitted_textures=common.CLASSES)
    np.testing.assert_array_equal(start["site"].heat.njsc, [report["njsc"]])
    initial = pkg.flatten(start)
    verify(len(initial) == 136, "cold initial schema")
    report.update(
        materials=inputs.materials(ctx, report["njsc"]),
        initial=store.saved(args.output / "initial.npz", initial),
        initial_clock=int(start["column"].clock),
        forcing_indices=ctx.first_step_bundle.domain.forcing_indices_zero_based.tolist(),
        date0=float(d._source_clock_setup(ctx).runtime.binding.date0),
        seed_gC=float(start["seed"][:12].sum()),
        prepare=store.elapsed(before),
        blocks={},
        years=[],
    )
    print(args.site, "initial", report["prepare"], flush=True)
    before = perf_counter(), process_time()
    raw, half = [], []
    for info, a, b in weather(ctx, payload, records):
        report["years"].append(info)
        raw.append(a)
        half.append(b)
        e = info["year"]
        if e in store.ENDS:
            report["blocks"][str(e)] = dict(
                first=e - 4,
                last=e,
                raw=store.saved(args.output / f"raw-{e}.npz", {k: np.concatenate([a[k] for a in raw]) for k in raw[0]}),
                half=store.saved(args.output / f"half-{e}.npz", source.join(half)),
            )
            raw.clear()
            half.clear()
            print(args.site, "through", e, flush=True)
    report["weather_and_write"] = store.elapsed(before)
    verify(inputs.checked_files(args.root)[1] == report["files"], "changed sources")
    parts = [pkg.read_npz(args.output / f"half-{k}.npz", report["blocks"][str(k)]["half"]) for k in store.ENDS]
    source.check_weather(source.join(parts), report["years"], start)
    if args.control:
        reference = args.output.parent / "input-01"
        verify(reference != args.output, "separate control required")
        old, pin = common.verified(reference, args.site, "input")
        for k in (
            "paper",
            "years",
            "date0",
            "forcing_indices",
            "effective",
            "seed_gC",
            "files",
            "initial",
            "materials",
        ):
            verify(old[k] == report[k], "reference mismatch " + k)
        values = 0
        for k in store.ENDS:
            for name in ("half", "raw"):
                path = f"{name}-{k}.npz"
                a = pkg.read_npz(reference / path, old["blocks"][str(k)][name])
                b = pkg.read_npz(args.output / path, report["blocks"][str(k)][name])
                verify(a.keys() == b.keys(), "reference columns")
                for key in a:
                    verify(a[key].shape == b[key].shape, "reference shape")
                    equal(a[key], b[key], path + " " + key)
                    values += a[key].size
        report["zero"] = dict(reference=pin, values=values, changed=0)
        print(report["zero"], flush=True)


if __name__ == "__main__":
    parser = common.parser(__doc__)
    parser.add_argument("--control", action="store_true")
    args = parser.parse_args()
    verify(common.CAMPAIGN == plan.NAME, "D9 required")
    common.job(args, "input", SOURCES, produce)
