"""PFT14 exchange experiment in the single active mineral column."""

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from jax_orchidee.sechiba import enerbil as en
from jax_orchidee.sechiba import hydrol as hy

from .causal_water import photo


def bare_limit(tile, root_k, tables, dz, weights, potential, corrected, gap):
    """hydrol_soil 6863-7174. Dummy column solve, no update to the real soil."""
    one = jnp.ones((1, 1))
    mcr, mcs = hy.USDA_MCR[1], hy.USDA_MCS[1]
    alt = hy.hydrol_alt_residual_all_tiles_from_results(
        (tile,),
        profil_froz=jnp.zeros((1, 11, 1)),
        kfact_root=root_k[:, :, None],
        mineral_tables=tables,
        mcr=jnp.array([mcr]),
        mcs=jnp.array([mcs]),
        dz_mm=dz,
        dt_days=1 / 48,
        free_drain_coef=one,
        resolv=one.astype(bool),
        mask_soiltile=one,
        evapot=jnp.atleast_1d(potential),
        evapot_penm=jnp.atleast_1d(corrected),
        frac_bare_ns=one * gap,
    )
    mc = tile.solve.mc_final

    def litter(v):
        return hy.hydrol_layer_moisture_content(v, dz)[:, :4].sum(1, keepdims=True)

    thickness = litter(jnp.ones_like(mc))
    return hy.hydrol_evap_bare_limit_diagnostic(
        tmcint=(mc @ weights)[:, None],
        tmc_dummy=alt.tmc,
        flux_bottom=alt.flux_bottom,
        mask_soiltile=one,
        soiltile=one,
        frac_bare_ns=one * gap,
        vegtot=one[:, 0],
        evapot=jnp.atleast_1d(potential),
        tmc_litter=litter(mc),
        tmc_litter_wilt=thickness * hy.USDA_MCW[1],
        tmc_litter_res=thickness * mcr,
        is_under_mcr=tile.solve.under_mcr.is_under_mcr[:, None],
    ).evap_bare_lim[0]


def correction(t, pb, rho, speed_drag, beta, potential):
    """enerbil_flux 1592-1640, with trial emissivity and warm unsaturated air."""
    slope = en.qsat_moisture_dev_qsatcalc(jnp.atleast_1d(t), jnp.atleast_1d(pb))[0]
    thermal = 4 * 0.96 * en.C_STEFAN * t**3 + rho * speed_drag * en.CP_AIR
    latent = en.CHALEV0 * rho * speed_drag * slope
    return potential * (thermal + latent * beta) / (thermal + latent)


class Air(NamedTuple):
    store: object
    resistance: object
    limit: object
    q: object


def wind_at_2m(speed, z0):
    return jnp.maximum(0.1, speed * jnp.abs(jnp.log(2 / z0) / jnp.log(10 / z0)))


def fractions(template, env, h, lai, vc, gas, air, drag, rho, qs):
    """Single active PFT14, warm surface, no snow or floodplain."""
    from jax_orchidee.sechiba.diffuco import diffuco_dew_vegetation_coefficient

    gap = jnp.exp(-lai)
    veget = 1 - gap
    capacity = 0.1 * veget * lai
    speed = jnp.maximum(env[5], 0.1)
    ratio = jnp.maximum(0.0, air.store / jnp.maximum(capacity, 1e-8))
    wet = veget * ratio / (1 + speed * drag * air.resistance)
    test = 1800 * wet * speed * drag * rho * (qs - env[2])
    scale = jnp.where(test > 0, jnp.minimum(1.0, air.store / jnp.where(test > 0, test, 1.0)), 1.0)
    released = jnp.where(h >= 1e-8, wet * (1 - scale), 0.0)
    wet = wet * scale
    exchange = dict(qsintveg=air.store, qsintmax=capacity, vbeta23=released, q_cdrag=drag, q_cdrag_pft=drag)
    gpp, tr, resistance = photo(template, env, h, lai, vc, gas, air.q, exchange=exchange)
    bare = jnp.minimum(air.limit, 1 - wet - tr)
    dew = qs < env[2]
    wet = jnp.where(dew, diffuco_dew_vegetation_coefficient(lai) * veget, wet)
    tr = jnp.where(dew, 0.0, tr)
    bare = jnp.where(dew, gap, bare)
    return gpp, tr, wet, bare, resistance, capacity


def interception(store, capacity, lai, rain, loss):
    intercepted = (1 - jnp.exp(-lai)) * 0.7 * rain
    work = store - loss + intercepted
    end = jnp.minimum(work, capacity)
    return end, rain - intercepted + (work - end)


def meteor(env):
    t, pb, q, sw, qs, wind, rain, lw, _ = env
    return jnp.array(
        [
            1.0,
            (t - 300.0) / 8.0,
            (qs - q) * 100.0,
            sw / 800.0,
            (lw - en.C_STEFAN * t**4) / 80.0,
            wind / 2.0,
            jnp.minimum(rain * 50, 1.0),
        ]
    )


def drag_design(env, prev_sat):
    a = meteor(env)
    dt = jnp.clip(100 * (prev_sat - env[4]), -1.0, 2.0)
    return jnp.concatenate((a, jnp.array([dt, jnp.maximum(dt, 0.0), dt * a[5], a[3] * a[5], a[5] ** 2])))


def heat_design(env, speed_drag, beta, prev_sat):
    """Trial surface humidity increment, conditional on all evaporation fractions."""
    a = meteor(env)
    d = a[2]
    b = jnp.maximum(beta, 0.0)
    v = speed_drag * 40.0
    dt = jnp.clip(100 * (prev_sat - env[4]), -1.0, 2.0)
    return jnp.concatenate(
        (
            a,
            jnp.array(
                [
                    dt,
                    v,
                    b,
                    b * d,
                    b * v * d,
                    a[3] * b,
                    a[3] * v,
                    a[3] * v * v,
                    dt * v,
                    dt * b,
                    v * b,
                    dt * v * b,
                    a[4] * v,
                    a[3] ** 2,
                ]
            ),
        )
    )


def fit_energy(env, f, end):
    def field(k):
        return f[k][1:end].ravel()

    x = env[1:end].reshape(-1, 9).copy()
    x[:, 5] = field("wspeed")
    prev = en.qsat_moisture_qsatcalc(field("surface_temp"), field("pb"))
    v = field("drag") * field("wspeed")
    demand = 1800 * field("rho") * v * (field("qsat_new") - field("qair"))
    beta = np.divide(
        field("bare") + field("wet") + field("transpir"), demand, out=np.zeros_like(v), where=abs(demand) > 1e-10
    )

    def ridge(x, y):
        a = np.asarray(x)
        scale = np.maximum(np.linalg.norm(a, axis=0), 1e-9)
        z = a / scale
        return np.linalg.solve(z.T @ z + 0.001 * np.eye(z.shape[1]), z.T @ y) / scale

    return ridge(jax.vmap(drag_design)(x, prev), v), ridge(
        jax.vmap(heat_design)(x, v, beta, prev), 100 * (field("qsat_new") - x[:, 4])
    )


def advance_month(step, template, dz, w, *, trace=False, heat_balance=False):
    """Optional diagnostic tail records fluxes and nodes, without changing the default API.

    Trace-only inputs following the original 14 columns are ground, bare,
    transpiration, then three binary override bits in the same order.
    """
    from .carbon_pilot import biomass
    from .feedback import canopy, feedback_day

    if heat_balance:
        from .threshold_energy import exchange_speed, update_temperature

    def advance(state, par, gas, coeff, weather, length, flags):
        def day(state, met):
            s, air, prev = state
            lai = s.carbon[0] * 0.0153

            def half(carry, item):
                soil, air, prev = carry
                env = item[:9]
                t, pb, q, _, qs, wind, rain, _, _ = env
                actual_speed, actual_prev, actual_v, actual_sat, actual_limit = item[9:14]
                speed = jnp.where(flags[0] > 0, actual_speed, wind)
                env = env.at[5].set(speed)
                rho = 100 * pb / (287.05 * t)
                if heat_balance:
                    # For the heat balance the third state is temperature (K).
                    ts = prev
                    prev = en.qsat_moisture_qsatcalc(jnp.atleast_1d(ts), jnp.atleast_1d(pb))[0]
                    v = exchange_speed(env, ts, air.q, coeff[0])
                else:
                    prev = jnp.where(flags[1] > 0, actual_prev, prev)
                    v = jnp.clip(drag_design(env, prev) @ coeff[0], 0.0001, 0.1)
                v = jnp.where(flags[2] > 0, actual_v, v)
                air = air._replace(limit=jnp.where(flags[4] > 0, actual_limit, air.limit))
                h = soil.us.sum()
                gpp, tr, wet, bare, r, capacity = fractions(template, env, h, lai, s.vc, gas, air, v / speed, rho, prev)
                beta = tr + wet + bare
                if heat_balance:
                    memory, sat = update_temperature(env, ts, prev, rho * v, beta, coeff[1])
                else:
                    sat = qs + jnp.clip(heat_design(env, v, beta, prev) @ coeff[1], -1.0, 2.0) / 100.0
                    sat = jnp.where(flags[3] > 0, actual_sat, sat)
                    memory = sat
                demand = 1800 * rho * v * (sat - q)
                evap = wet * demand
                intercepted = (1 - jnp.exp(-lai)) * 0.7 * rain
                evap = jnp.where(flags[5] > 0, jnp.minimum(evap, air.store + intercepted), evap)
                store, ground = interception(air.store, capacity, lai, rain, evap)
                transp = jnp.where(h > 1e-8, tr * demand, 0.0)
                net = ground - bare * demand
                if trace:
                    forced_ground, forced_bare, forced_tr = jnp.where(
                        item[17:20] > 0, item[14:17], jnp.array([ground, bare * demand, transp])
                    )
                    external = forced_ground - forced_bare - net
                    net = forced_ground - forced_bare
                    transp = jnp.where(h > 1e-8, forced_tr, 0.0)
                after, stress, tile, k, tab = step(soil, net, transp)
                a = tile.solve
                potential = jnp.maximum(0.0, demand)
                corr = correction(t, pb, rho, v, beta, potential)
                limit = bare_limit(tile, k, tab, dz, w, potential, corr, jnp.exp(-lai))
                err = (
                    w @ (after.mc - soil.mc)
                    + store
                    - air.store
                    - rain
                    + evap
                    + bare * demand
                    + transp
                    + a.dr_ns_final[0]
                    + a.ru_ns_final[0]
                )
                new = Air(store, r, limit, jnp.maximum(q, beta * sat))
                if trace:
                    err -= external
                row = jnp.array([gpp, transp, ground, bare * demand, evap, stress, err, store, v, sat])
                if trace:
                    row = jnp.concatenate((row, after.mc, after.roots, after.us, jnp.array([net])))
                return (after, new, memory), row

            (soil, air, prev), f = jax.lax.scan(half, (s.soil, air, prev), met)
            temp = met[:, 0].mean() - 273.15
            root = (19 * s.temp + temp) / 20
            moist = (6 * s.moist + f[:, 5].mean()) / 7
            carbon, b = feedback_day(
                s.carbon, jnp.array([f[:, 0].sum(), temp, root, jnp.clip(moist, 0.1, 1.0)]), par[:3]
            )
            new = s._replace(
                soil=soil, carbon=carbon, moist=moist, temp=root, vc=canopy(carbon, par[3])[1], humidity=air.q
            )
            res = carbon[:12].sum() - s.carbon[:12].sum() - b.npp + b.turnover.sum() + b.dead.sum()
            out = jnp.concatenate(
                (
                    f[:, :5].sum(0),
                    jnp.array([b.npp, soil.mc @ w, res, jnp.max(abs(f[:, 6])), f[:, 7].min()]),
                    biomass(carbon),
                    soil.roots,
                )
            )
            if trace:
                out = jnp.concatenate((out, f.ravel()))
            return (new, air, prev), out

        def padded(s, item):
            met, active = item
            width = 23 + 48 * 44 if trace else 23
            return jax.lax.cond(active, lambda x: day(x, met), lambda x: (x, jnp.zeros(width)), s)

        return jax.lax.scan(padded, state, (weather, jnp.arange(31) < length))

    return advance
