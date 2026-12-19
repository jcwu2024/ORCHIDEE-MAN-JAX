"""A day's source C3 GPP and stomatal conductance at supplied inlet states.

One conservative daily plant state, 48 atmospheric intervals, and 48
corresponding entry humrel/qsurf values. All source C3 optical layers and
tropical controls are retained. Canopy resistance and ENERBIL are downstream
of these two outputs and need no prognostic operands here.
"""

from typing import NamedTuple

import jax.numpy as jnp

from jax_orchidee.sechiba import diffuco as df


class DailyCanopy(NamedTuple):
    gpp: object
    gsmean: object
    assimilate: object


TEMPERATURE = (
    "e_kmc",
    "e_kmo",
    "e_sco",
    "e_gamma_star",
    "e_rd",
    "e_jmax",
    "d_jmax",
    "asj",
    "bsj",
    "e_vcmax",
    "d_vcmax",
    "asv",
    "bsv",
    "e_gm",
    "d_gm",
    "s_gm",
    "brjv",
    "gm25",
    "stress_gm",
    "stress_gs",
    "g0",
    "kmc25",
    "kmo25",
    "sco25",
    "gamma_star25",
)


def evaluate(site, plant, air, inundation, humrel, qsurf):
    """Run the original 20-layer C3 function on 48 independent half-hours.

    Source: DIFFUCO diffuco_trans_co2_activity; vapor-pressure/boundary
    conductance; temperature responses; exact Yin layer integration; PFT14
    salinity/inundation controls. In diffuco_trans_co2_outputs_from_fvcb,
    GPP and gsmean are assigned before any calculation of canopy resistance
    or transpiration/wet-canopy beta. Units and sign are native.
    """
    p = site.exchange.parameters
    h = jnp.asarray(humrel, dtype=jnp.float64)
    q = jnp.asarray(qsurf, dtype=jnp.float64)
    if h.shape != (48,) or q.shape != (48,):
        raise ValueError("one day requires 48 half-hour entry humidities")
    sw, t, pb, ca = (jnp.asarray(getattr(air, k), dtype=h.dtype) for k in ("swdown", "temp_air", "pb", "ccanopy"))
    if any(x.shape != h.shape for x in (sw, t, pb, ca)):
        raise ValueError("one day requires 48 half-hour atmospheric inputs")

    def vector(x):
        return jnp.broadcast_to(jnp.asarray(x, dtype=h.dtype), h.shape)

    lai, veget, growth, vmax = (
        vector(x)
        for x in (
            plant.lai,
            plant.veget,
            plant.temp_growth,
            site.heat.veget_max[0, 1],
        )
    )
    empty = jnp.zeros_like(h[:, None])
    activity = df.diffuco_trans_co2_activity(
        swdown=sw,
        humrel=h[:, None],
        veget=veget[:, None],
        veget_max=vmax[:, None],
        lai=lai[:, None],
        qsintveg=empty,
        qsintmax=empty,
        temp_growth=growth,
        tphoto_min=jnp.atleast_1d(p["tphoto_min"]),
        tphoto_max=jnp.atleast_1d(p["tphoto_max"]),
        ok_laidev=jnp.asarray([False]),
    )
    active = activity.assimilate[:, 0]

    # The native vector C3 computes working layers even where the source
    # gate is closed. Feed finite operands solely on those unselected rows;
    # the original activity and layer mask still enforce exact zero outputs.
    # Without this guard dry darkness encounters sqrt(0) in electron
    # transport; zero cotangents alone cannot prevent 0*inf in reverse AD.
    def protect(value, dormant):
        return jnp.where(active, value, dormant)

    h_active = protect(activity.water_lim[:, 0], 0.7)
    t_active = protect(t, 298.0)
    pb_active = protect(pb, 1005.0)
    sw_active = protect(sw, 500.0)
    q_active = protect(q, 0.014)
    ca_active = protect(ca, 375.0)
    lai_active = protect(lai, 1.5)
    vc_active = protect(vector(plant.vcmax), 40.0)
    growth_active = protect(growth, (p["tphoto_min"] + p["tphoto_max"]) / 2)
    arjv_active = protect(vector(site.arjv), 2.45)

    qsatt = df.diffuco_trans_co2_qsatt_explicit(t2m=t_active, pb=pb_active)
    vpd = df.diffuco_vpd_boundary_conductance(
        qsurf=q_active,
        qsatt=qsatt,
        t2m=t_active,
        pb=pb_active,
        water_lim=h_active[:, None],
        a1=jnp.atleast_1d(p["a1"]),
        b1=jnp.atleast_1d(p["b1"]),
        stress_gs=jnp.atleast_1d(p["stress_gs"]),
    )
    photo = df.diffuco_photo_temperature_response(
        t2m=t_active,
        temp_growth=growth_active,
        vcmax=vc_active,
        water_lim=h_active,
        arjv=arjv_active,
        **{k: p[k] for k in TEMPERATURE},
    )
    light = p["lai_light"]
    canopy = df.diffuco_c3_canopy_layer_integrals(
        assimilate=active,
        lai=lai_active,
        laitab=light.laitab,
        light=light.light[0],
        vc=photo.vc,
        vj=photo.vj,
        vcmax=vc_active,
        t_rd=photo.t_rd,
        water_lim=h_active,
        swdown=sw_active,
        ca=ca_active,
        gamma_star=photo.gamma_star,
        kmc=photo.kmc,
        kmo=photo.kmo,
        sco=photo.sco,
        gm=photo.gm,
        gb_co2=vpd.gb_co2,
        g0var=photo.g0var,
        fvpd=vpd.fvpd[:, 0],
        ext_coeff=p["ext_coeff"],
        alpha_ll=p["alpha_ll"],
        theta=p["theta"],
        stress_vcmax=p["stress_vcmax"],
    )
    gpp = df.pft14_gpp_from_assimilation(
        canopy.assimtot,
        veget_max=vmax,
        dt_sechiba=site.exchange.dt,
        control_salinity=site.salt,
        control_inudate=inundation,
    )
    return DailyCanopy(jnp.where(active, gpp, 0.0), jnp.where(active, canopy.gstot, 0.0), active)


def _matrix_columns():
    from .compact_exchange import ExchangeInputs

    return {k: k for k in ExchangeInputs._fields}


def _boundary(folder):
    import numpy as np

    from .delivery_capture import verify
    from .live_summary import hash_file, read_json

    manifest = read_json(folder / "run.json")
    verify(manifest["verified"] == 2 and hash_file(folder / "boundary.npz") == manifest["boundary"], "boundary digest")
    names = _matrix_columns()
    names.update(t2m="temp_air", humrel="humrel_in", rstruct="rstruct_in")
    with np.load(folder / "boundary.npz", allow_pickle=False) as z:
        matrix = np.stack([z["exchange__" + name] for name in names.values()], axis=-1)
        gpp, gsmean, active = (z["exchange__" + k] for k in ("gpp", "gsmean", "assimilate"))
        clock = z["istp"]
    return matrix, gpp, gsmean, active, clock, manifest


def _drought(folder):
    import numpy as np

    from .delivery_capture import verify
    from .live_summary import hash_file, read_json

    manifest = read_json(folder / "run.json")
    verify(hash_file(folder / "stages.npz") == manifest["frames"], "annual stage digest")
    with np.load(folder / "stages.npz", allow_pickle=False) as z:
        dry = z["humrel"] == 0
        light = z["swdown"] > 1e-8
        dark = z["swdown"] == 0
        candidates = np.flatnonzero((dry & light).any(axis=1) & (dry & dark).any(axis=1))
        verify(candidates.size >= 3, "zero-supply visible and dark days")
        indices = candidates[[0, candidates.size // 2, -1]]
        names = _matrix_columns()
        names.update(
            u="wspeed",
            temp_sol="surface_temp",
            qsintveg="store_in",
            qsintmax="capacity",
            rstruct="resistance",
            evap_bare_lim="limit",
            q_cdrag="drag",
            rau="rho",
        )
        arrays = {}
        for k, name in names.items():
            if k == "v":
                arrays[k] = np.zeros((len(indices), 48))
            elif k == "tot_bare_soil":
                arrays[k] = 1 - z["veget"][indices]
            else:
                arrays[k] = z[name][indices]
        matrix = np.stack(list(arrays.values()), axis=-1)
        return indices, matrix, z["gpp"][indices], z["istp"][indices], manifest


def _parameters(site, plant, inundation):
    return jnp.stack([plant.vcmax, site.arjv, site.salt, inundation, plant.lai, plant.veget, plant.temp_growth])


def _changed(site, plant, parameters):
    vc, arjv, salt, inundation, lai, veget, growth = parameters
    return (
        site._replace(arjv=arjv, salt=salt),
        plant._replace(vcmax=vc, lai=lai, veget=veget, temp_growth=growth),
        inundation,
    )


def _daily_values(site, plant, air, parameters, h, q):
    site, plant, tide = _changed(site, plant, parameters)
    y = evaluate(site, plant, air, tide, h, q)
    return jnp.stack((y.gpp, y.gsmean), axis=-1)


def _source_values(site, plant, air, matrix, parameters, h, q):
    """Full compact source exchange, with observed unused operands for proof."""
    import jax

    from .compact_exchange import ExchangeInputs
    from .compact_safe_c3 import exchange

    site, plant, tide = _changed(site, plant, parameters)

    def point(row, sw, t, pb, ca, h_i, q_i):
        x = ExchangeInputs(*row)._replace(
            swdown=sw,
            t2m=t,
            pb=pb,
            ca=ca,
            humrel=h_i,
            qsurf=q_i,
            vcmax=plant.vcmax,
            arjv=site.arjv,
            control_salinity=site.salt,
            control_inudate=tide,
            lai=plant.lai,
            veget=plant.veget,
            temp_growth=plant.temp_growth,
        )
        y = exchange(site.exchange, x)
        return jnp.stack((y.gpp, y.gsmean))

    return jax.vmap(point)(matrix, air.swdown, air.temp_air, air.pb, air.ccanopy, h, q)


def _error(x, y):
    import numpy as np

    x, y = np.asarray(x), np.asarray(y)
    return dict(
        max_abs=float(np.max(np.abs(x - y))),
        relative_l2=float(np.linalg.norm(x - y) / np.linalg.norm(y)) if np.linalg.norm(y) else None,
    )


def validate(root, output, proc):
    """Verify packaged native inputs and bounded real source-entry gradient readbacks."""
    import json
    import subprocess
    import sys

    import jax
    import numpy as np

    import jax_orchidee
    from jax_orchidee.runners.run_identity import runtime_identity

    from .compact_exchange import ExchangeInputs
    from .compact_package import load
    from .delivery_capture import verify
    from .live_summary import hash_file

    base = root / "outputs/research/monthly_coarse_graining/compact_20261219"
    ident = runtime_identity()
    verify(jax.config.x64_enabled and jax.default_backend() == "cpu" and proc.cpu_affinity() == [12], "CPU12 x64")
    physics = subprocess.check_output(["git", "rev-parse", "HEAD:jax_orchidee"], text=True).strip()
    fields = ExchangeInputs._fields

    def direction(p, h, q):
        return (
            jnp.array([0.05, 0.01, 0.001, 0.01, 0.002, 0.002, 0.01], dtype=p.dtype),
            jnp.full_like(h, 0.001),
            jnp.full_like(q, 0.0001),
        )

    def daily_jvp(site, plant, air, params, h, q):
        return jax.jvp(
            lambda p, h, q: _daily_values(site, plant, air, p, h, q), (params, h, q), direction(params, h, q)
        )

    def source_jvp(site, plant, air, matrix, params, h, q):
        return jax.jvp(
            lambda p, h, q: _source_values(site, plant, air, matrix, p, h, q), (params, h, q), direction(params, h, q)
        )

    daily = jax.jit(evaluate)
    d_jvp = jax.jit(daily_jvp)
    s_jvp = jax.jit(source_jvp)

    def loss(site, plant, air, p, h, q):
        return _daily_values(site, plant, air, p, h, q).sum()

    reverse = jax.jit(jax.grad(loss, argnums=(3, 4, 5)))
    records = {}

    def check_day(site, plant, air, matrix, gpp, gsmean, active, clock):
        def column(name):
            return matrix[:, fields.index(name)]

        for name in (
            "lai",
            "veget",
            "vcmax",
            "temp_growth",
            "arjv",
            "control_salinity",
            "control_inudate",
            "veget_max",
        ):
            np.testing.assert_array_equal(column(name), np.full(48, column(name)[0]), err_msg=name)
        for actual, name in ((air.swdown, "swdown"), (air.temp_air, "t2m"), (air.pb, "pb"), (air.ccanopy, "ca")):
            np.testing.assert_allclose(actual, column(name), rtol=2e-14, atol=0, err_msg=name)
        for actual, name in (
            (site.arjv, "arjv"),
            (site.salt, "control_salinity"),
            (site.heat.veget_max[0, 1], "veget_max"),
        ):
            np.testing.assert_array_equal(np.asarray(actual), column(name)[0], err_msg=name)
        plant = plant._replace(**{k: column(k)[0] for k in ("lai", "veget", "vcmax", "temp_growth")})
        tide = column("control_inudate")[0]
        h, q = (jnp.asarray(column(name)) for name in ("humrel", "qsurf"))
        y = daily(site, plant, air, tide, h, q)
        np.testing.assert_allclose(y.gpp, gpp, rtol=1e-11, atol=1e-12)
        if gsmean is not None:
            np.testing.assert_allclose(y.gsmean, gsmean, rtol=1e-11, atol=1e-12)
            np.testing.assert_array_equal(y.assimilate, active)
        params = _parameters(site, plant, tide)
        dv, dt = d_jvp(site, plant, air, params, h, q)
        sv, st = s_jvp(site, plant, air, jnp.asarray(matrix), params, h, q)
        np.testing.assert_allclose(dv, sv, rtol=1e-11, atol=1e-12)
        np.testing.assert_allclose(dt, st, rtol=1e-9, atol=1e-10)
        grad = reverse(site, plant, air, params, h, q)
        verify(all(np.isfinite(v).all() for v in (*grad, dt, st)), "finite day gradient")
        direction_dot = float(sum(jnp.vdot(a, b) for a, b in zip(grad, direction(params, h, q), strict=True)))
        np.testing.assert_allclose(direction_dot, np.asarray(dt).sum(), rtol=1e-9, atol=1e-10)
        verify(proc.memory_info().peak_wset < 2 * 2**30, "2 GiB diagnostic limit")
        return dict(
            istp=[int(clock[0]), int(clock[-1])],
            active=int(np.sum(y.assimilate)),
            zero_supply_dark=int(((h == 0) & (air.swdown == 0)).sum()),
            gpp_recorded=_error(y.gpp, gpp),
            gsmean_recorded=None if gsmean is None else _error(y.gsmean, gsmean),
            full_source={k: _error(dv[:, i], sv[:, i]) for i, k in enumerate(("gpp", "gsmean"))},
            jvp={k: _error(dt[:, i], st[:, i]) for i, k in enumerate(("gpp", "gsmean"))},
            reverse_dot=direction_dot,
            forward_dot=float(np.asarray(dt).sum()),
            finite=True,
        )

    for site_code in ("109", "359"):
        args, origin, _ = load(base / "cases" / site_code, ident, physics)
        site, state, _, days, _, _ = args
        matrix, gpp, gsmean, active, clock, manifest = _boundary(base / "frames-v2" / site_code)
        verify(origin["bundle"]["start"]["initial_clock"] == manifest["initial_clock"], "case boundary clock")
        checks = []
        for i in range(2):
            air = jax.tree.map(lambda a: a[i], days.air)
            checks.append(check_day(site, state.plant, air, matrix[i], gpp[i], gsmean[i], active[i], clock[i]))
        records[site_code] = dict(
            case=origin["case"], forcing=origin["forcing"], boundary=manifest["boundary"], checks=checks
        )
        if site_code == "109":
            indices, matrix, gpp, clock, stage = _drought(
                root / "outputs/research/monthly_coarse_graining/annual_horizon_20261219/109-boundary"
            )
            checks = []
            for j, i in enumerate(indices):
                checks.append(
                    check_day(
                        site,
                        state.plant,
                        jax.tree.map(lambda a: a[i], days.air),
                        matrix[j],
                        gpp[j],
                        None,
                        None,
                        clock[j],
                    )
                )
            records["109_drought"] = dict(stage=stage["frames"], days=(indices + 1).tolist(), checks=checks)
    report = dict(
        command=sys.argv,
        head=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        physics=physics,
        python=sys.executable,
        module=jax_orchidee.__file__,
        jax=jax.__version__,
        cpu=proc.cpu_affinity(),
        x64=jax.config.x64_enabled,
        peak_mib=proc.memory_info().peak_wset / 2**20,
        script_sha256=hash_file(__import__("pathlib").Path(__file__)),
        records=records,
    )
    output.mkdir(parents=True, exist_ok=False)
    (output / "run.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf8")
    return report


if __name__ == "__main__":
    import argparse
    from pathlib import Path

    from .paired_cost import pin

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--cpu", type=int, default=12)
    args = p.parse_args()
    validate(args.root, args.output, pin(args.cpu))
