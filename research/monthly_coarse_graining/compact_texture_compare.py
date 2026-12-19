"""Independent generic HYDROL comparison for the admitted mineral classes."""

from functools import partial

import jax.numpy as jnp

from jax_orchidee.sechiba import hydrol as hy

from . import compact_texture as texture


def native_physical(config, state, exchange, ae, ground, sink, frac_bare, *, njsc):
    mc = state.soil.mc[None]
    one = jnp.ones(1, dtype=mc.dtype)
    zero = jnp.zeros_like(one)
    mcr, mcs = one * jnp.asarray(hy.USDA_MCR)[njsc - 1], one * jnp.asarray(hy.USDA_MCS)[njsc - 1]
    ice = jnp.zeros_like(mc)
    # Warm case contract. In the native kernel temperature affects only the
    # below-freezing infiltration gate. Keep OK_FREEZE_CWRR for post-solve routing.
    tile = hy.hydrol_soil_tile_explicit_step(
        water2infilt=zero,
        ae_ns_tile=jnp.atleast_1d(ae),
        subsinksoil=zero,
        precisol_ns_tile=jnp.atleast_1d(ground),
        reinfiltration_soil=zero,
        is_crop_soil=False,
        mc=mc,
        mcl=hy.hydrol_mc_to_mcl(mc, ice, mcr),
        profil_froz=ice,
        mcr=mcr,
        mcs=mcs,
        dz_mm=config.dz,
        dt_days=1.0 / 48.0,
        free_drain_coef=one,
        rootsink=sink[None],
        resolv=one.astype(bool),
        mask_soiltile=one,
        kfact_root=config.root_k,
        ks=hy.USDA_KS,
        kfact=config.tables.kfact.T,
        kfact_layout="point",
        njsc=njsc,
        mineral_tables=config.tables,
        reinf_slope=zero,
        soil_tile_index=4,
        ok_freeze_cwrr=True,
        temp_hydro=jnp.full_like(mc, 273.15),
        route_over_mcs=True,
        correct_negative_runoff=True,
        zz_mm=config.zz,
        zmaxh_m=2.0,
        smooth_under_mcr=True,
    )
    dummy = hy.hydrol_alt_residual_all_tiles_from_results(
        (tile,),
        profil_froz=ice[..., None],
        kfact_root=config.root_k[..., None],
        mineral_tables=config.tables,
        mcr=mcr,
        mcs=mcs,
        dz_mm=config.dz,
        dt_days=1.0 / 48.0,
        free_drain_coef=one[:, None],
        resolv=one[:, None].astype(bool),
        mask_soiltile=one[:, None],
        evapot=jnp.atleast_1d(exchange.potential),
        evapot_penm=jnp.atleast_1d(exchange.penman),
        frac_bare_ns=jnp.reshape(frac_bare, (1, 1)),
        ok_freeze_cwrr=True,
    )
    solve = tile.solve
    tmc = hy.hydrol_total_moisture_content(solve.mc_final, config.dz)[0]
    return (
        solve.mc_final[0],
        solve.ru_ns_final[0],
        solve.dr_ns_final[0],
        solve.under_mcr.is_under_mcr[0],
        tmc,
        dummy.tmc[0, 0],
        dummy.flux_bottom[0, 0],
    )


def native_water_step(config, state, exchange, njsc):
    """Use original HYDROL tile and dummy solves on the actual texture."""
    return texture.water_step(config, state, exchange, njsc, physical=partial(native_physical, njsc=njsc))


def _native_exchange(site, plant, old, air, inundation, aero):
    from . import compact_exchange as exchange

    return exchange.exchange(
        site.exchange,
        exchange.ExchangeInputs(
            swdown=air.swdown,
            qair=air.qair,
            qsurf=old.qsurf,
            t2m=air.temp_air,
            temp_growth=plant.temp_growth,
            pb=air.pb,
            u=aero.u,
            v=aero.v,
            temp_sol=old.ground_temperature,
            ca=air.ccanopy,
            vcmax=plant.vcmax,
            arjv=site.arjv,
            control_salinity=site.salt,
            control_inudate=inundation,
            humrel=old.humrel,
            veget=plant.veget,
            veget_max=site.heat.veget_max[0, 1],
            lai=plant.lai,
            qsintveg=old.soil.store,
            qsintmax=site.water.interception_capacity * plant.veget * plant.lai,
            rstruct=old.rstruct,
            evap_bare_lim=old.soil.limit,
            q_cdrag=aero.q_cdrag,
            rau=aero.rau,
            tot_bare_soil=1.0 - plant.veget,
        ),
    )


def actual_frames(site, initial, params, days):
    """One source day, compare each process on the same live entering frame."""
    import jax

    from . import compact_fast, compact_heat, compact_heat_scan, compact_water
    from .compact_prepare import moisture

    day = jax.tree.map(lambda a: a[0], days)
    state = jax.lax.cond(day.new_year, lambda z: texture.reset(site, z, day.air.pb[0]), lambda z: z, initial)
    factors = compact_heat_scan.prepare_factors(site.heat)

    def water_step(config, column, exchange):
        return texture.water_step(config, column, exchange, site.heat.njsc)

    def half_hour(old, air):
        new, (_, _, detail) = compact_fast._half_hour(
            site, state.plant, old, air, state.inundation, factors, water_step, trace=True
        )
        aero, x, e, w, t, _, column, _ = detail
        source_x = _native_exchange(site, state.plant, old, air, state.inundation, aero)
        flux = compact_water.WaterExchange(
            air.precip_rain, e.wet, e.bare, e.transpir, e.evapot, e.evapot_penm, state.plant.veget, state.plant.lai
        )
        source_column, source_w = native_water_step(site.water, old.soil, flux, site.heat.njsc)
        source_t = compact_heat.compact_heat_step(
            old.thermal,
            moisture(w.shumdiag_perma, w.mc_layh, w.mcl_layh, w.soilmoist),
            e.temp_sol[None],
            air.pb[None],
            site.heat,
            **site.snow,
        )
        source = dict(exchange=source_x, water=source_w, column=source_column, heat=source_t)
        candidate = dict(exchange=x, water=w, column=column, heat=t)
        return new, (source, candidate)

    return jax.lax.scan(half_hour, state.fast, day.air)[1]


def main():
    import argparse
    import json
    import os
    import subprocess
    import sys
    from pathlib import Path
    from time import perf_counter, process_time

    import jax
    import numpy as np
    import psutil
    from jax.experimental import checkify

    import jax_orchidee
    from jax_orchidee.runners.run_identity import runtime_identity

    from . import compact_model, compact_package
    from .compact_fast_compare import comparison, fields
    from .compact_sites import free_virtual_kib
    from .delivery_capture import verify
    from .fit_water import scripts

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("forward", "jvp", "frames"))
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--days", type=int, default=367)
    args = parser.parse_args()
    proc = psutil.Process()
    proc.cpu_affinity([20])
    verify(free_virtual_kib() > 7 * 1024**2, "FreeVirtualMemory below 7 GiB")
    verify(os.environ.get("PJRT_NPROC") == "1" and jax.config.x64_enabled and jax.default_backend() == "cpu", "CPU x64")
    ident = runtime_identity()
    physics = subprocess.check_output(["git", "rev-parse", "HEAD:jax_orchidee"], text=True).strip()
    sources = compact_package.SOURCES + (
        "compact_texture",
        "compact_texture_compare",
        "compact_fast",
        "compact_heat_scan",
        "compact_water_scan",
    )
    code = scripts(sources)
    outdir = args.base / "texture" / "validation"
    outdir.mkdir(parents=True, exist_ok=True)
    nday = 1 if args.phase == "frames" else args.days
    sites = ("185", "281", "299") if args.phase == "frames" else ("109", "359")
    data = {}
    origins = {}
    for name in sites:
        site_dir = args.base / ("texture/cases" if args.phase == "frames" else "cases") / name
        (site, initial, params, days, _, _), origin, met = compact_package.load(site_dir, ident, physics, learned=False)
        verify(nday <= len(days.new_year), "insufficient forcing")
        cut = jax.tree.map(lambda a: a[:nday], days)
        data[name] = jax.device_put((site, initial, params, cut))
        origins[name] = dict(
            origin=origin,
            texture=int(site.heat.njsc[0]),
            new_year=np.flatnonzero(cut.new_year).tolist(),
            clock=np.asarray(cut.end_clock)[[0, -1]].tolist(),
        )
    results = {}
    builds = {}

    def compile_for(fun, *inputs):
        begin = perf_counter()
        cpu = process_time()
        exe = jax.jit(checkify.checkify(fun)).lower(*inputs).compile()
        verify(proc.memory_info().peak_wset < 3.4 * 2**30, "memory cap")
        return exe, dict(wall=perf_counter() - begin, cpu=process_time() - cpu)

    def execute(fun, *inputs):
        begin = perf_counter()
        cpu = process_time()
        err, out = jax.block_until_ready(fun(*inputs))
        err.throw()
        verify(proc.memory_info().peak_wset < 3.4 * 2**30, "memory cap")
        return jax.device_get(out), dict(wall=perf_counter() - begin, cpu=process_time() - cpu)

    first = data[sites[0]]
    if args.phase == "frames":
        executable, builds["frames"] = compile_for(actual_frames, *first)
        for name in sites:
            (a, b), timing = execute(executable, *data[name])
            compare = comparison(fields(a), fields(b))
            results[name] = dict(
                timing=timing, comparison=compare, assimilating=int(np.asarray(b["exchange"].assimilate).sum())
            )
            np.savez_compressed(
                outdir / f"{name}-frames.npz",
                **{
                    f"{key}.{field}": value
                    for key, vals in (("native", a), ("texture", b))
                    for field, value in fields(vals).items()
                },
            )
            print(name, "frames", compare["scaled_pass"], results[name]["assimilating"], flush=True)
    else:
        models = {"source": compact_model.integrate, "texture": texture.integrate}
        if args.phase == "jvp":

            def directional(fun):
                def step(site, initial, params, days, direction):
                    def obs(scale):
                        return fun(site, initial, params * scale, days)[1].obs

                    return jax.jvp(obs, (jnp.ones_like(params),), (direction,))

                return step

            models = {key: directional(fun) for key, fun in models.items()}
            directions = jnp.eye(4, dtype=jnp.float64)
            first = first + (directions[0],)
        exes = {}
        for key, fun in models.items():
            exes[key], builds[key] = compile_for(fun, *first)
            print("compiled", key, builds[key], flush=True)
        for name in sites:
            payload = data[name]
            vals = {}
            timings = {}
            for key, exe in exes.items():
                if args.phase == "forward":
                    vals[key], timings[key] = execute(exe, *payload)
                else:
                    out = [execute(exe, *payload, d) for d in directions]
                    vals[key] = np.stack([pair[0][1] for pair in out])
                    timings[key] = [pair[1] for pair in out]
            a, b = vals["source"], vals["texture"]
            if args.phase == "forward":
                da, db = fields(a[1]), fields(b[1])
                compare = dict(
                    daily=comparison(da, db, np.asarray(a[1].clock)), final=comparison(fields(a[0]), fields(b[0]))
                )
                np.savez_compressed(outdir / f"{name}-{nday}-forward.npz", source=a[1].obs, texture=b[1].obs)
            else:
                compare = dict(
                    max_daily=float(np.max(np.abs(a - b))),
                    max_mean=float(np.max(np.abs(a.mean(1) - b.mean(1)))),
                    daily_close=bool(np.allclose(a, b, atol=1e-8, rtol=1e-7)),
                    mean_close=bool(np.allclose(a.mean(1), b.mean(1), atol=1e-9, rtol=1e-8)),
                    finite=bool(np.isfinite(a).all() and np.isfinite(b).all()),
                    source_mean=a.mean(1).tolist(),
                    texture_mean=b.mean(1).tolist(),
                )
                np.savez_compressed(outdir / f"{name}-{nday}-jvp.npz", source=a, texture=b)
            results[name] = dict(timing=timings, comparison=compare)
            print(
                name,
                args.phase,
                (
                    {k: v for k, v in compare.items() if k not in ("daily", "final", "source_mean", "texture_mean")}
                    if args.phase == "jvp"
                    else {k: v["scaled_pass"] for k, v in compare.items()}
                ),
                flush=True,
            )
    verify(code == scripts(sources), "source changed during validation")
    report = dict(
        phase=args.phase,
        days=nday,
        command=sys.argv,
        python=sys.executable,
        module=jax_orchidee.__file__,
        runtime=ident,
        physics=physics,
        source=code,
        origins=origins,
        builds=builds,
        results=results,
        cpu_affinity=proc.cpu_affinity(),
        peak_mib=proc.memory_info().peak_wset / 2**20,
    )
    (outdir / f"{args.phase}-{nday}.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf8")


if __name__ == "__main__":
    main()
