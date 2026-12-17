"""Active mineral tile of PFT14. Research harness, no changes to the driver."""

from typing import NamedTuple

import jax.numpy as jnp
import numpy as np

from jax_orchidee.sechiba import hydrol as hy

from .delivery_capture import verify


class Soil(NamedTuple):
    mc: object
    roots: object
    us: object


def support(mc, last, dz, under):
    """hydrol_soil 6473-6521, 6571-6727. Texture 2, local peat off, old stress."""
    sm = hy.hydrol_layer_moisture_content(mc, dz)[0]
    wilt = hy.hydrol_layer_moisture_content(jnp.full_like(mc, hy.USDA_MCW[1]), dz)[0]
    full = hy.hydrol_layer_moisture_content(jnp.full_like(mc, hy.USDA_MCF[1]), dz)[0]
    span = full - wilt
    factor = jnp.clip((sm - wilt) / (hy.USDA_PCENT[1] * span) * span / span, 0, 1).at[0].set(0.0)
    possible = jnp.where(last > 0, factor, 0.0)
    total = possible.sum()
    roots = jnp.where(total > 0, possible / jnp.where(total > 0, total, 1.0), last)
    us = jnp.where(under, 0.0, factor * roots)
    growth = jnp.sum(jnp.clip((sm - wilt) * span / span**2, 0, 1) * roots)
    return Soil(mc, roots, us), growth


def column(dz_mm, zz_mm, *, with_tile=False):
    """Build site-constant tables once. Only the unfrozen, unponded single active tile."""
    dz, zz = jnp.asarray(dz_mm), jnp.asarray(zz_mm)
    verify(dz.shape == zz.shape == (11,) and np.isclose(np.sum(dz_mm), 2000), "soil grid")
    njsc = jnp.array([2])
    zero = jnp.zeros(1)
    one = jnp.ones(1)
    mcr, mcs = one * hy.USDA_MCR[1], one * hy.USDA_MCS[1]
    tables = hy.build_mineral_cwrr_tables(njsc, mcs, zz / 1000)
    root_k = hy._hydrol_vegupd_kfact_root_jit(
        veget=jnp.array([[0.0, 1.0]]),
        veget_max=jnp.array([[0.0, 1.0]]),
        soiltile=one[:, None],
        vegtot=one,
        humcste=jnp.array([0.0, 0.8]),
        zz_mm=zz,
        njsc=njsc,
        pref_indices=(0, 0),
        peat_hydro=False,
    )[-1][:, :, 0]

    def evolve(soil, net, tr):
        # Signed surface supply after interception and bare soil evaporation.
        mc, roots, us = soil
        h = us.sum()
        sink = jnp.where(h > 1e-8, tr * (us / jnp.where(h > 1e-8, h, 1.0)), 0.0)
        result = hy.hydrol_soil_tile_explicit_step(
            water2infilt=zero,
            ae_ns_tile=zero - net,
            subsinksoil=zero,
            precisol_ns_tile=zero,
            reinfiltration_soil=zero,
            is_crop_soil=False,
            mc=mc[None],
            mcl=mc[None],
            profil_froz=jnp.zeros((1, 11)),
            mcr=mcr,
            mcs=mcs,
            dz_mm=dz,
            dt_days=1 / 48,
            free_drain_coef=one,
            rootsink=sink[None],
            resolv=one.astype(bool),
            mask_soiltile=one,
            kfact_root=root_k,
            ks=hy.USDA_KS,
            kfact=tables.kfact.T,
            kfact_layout="point",
            njsc=njsc,
            mineral_tables=tables,
            reinf_slope=zero,
            soil_tile_index=4,
            route_over_mcs=True,
            correct_negative_runoff=True,
            zz_mm=zz,
            zmaxh_m=2.0,
            smooth_under_mcr=True,
        )
        a = result.solve
        after, growth = support(a.mc_final[0], roots, dz, a.under_mcr.is_under_mcr[0])
        if with_tile:
            return after, growth, result, root_k, tables
        return after, growth, a.dr_ns_final[0], a.ru_ns_final[0]

    return evolve


class Start(NamedTuple):
    soil: Soil
    carbon: object
    moist: object
    temp: object
    vc: object
    humidity: object


def photo(template, env, h, lai, vc, climate, q, *, exchange=None):
    """Reuse the unmodified C3 kernel for both carbon and canopy conductance."""
    from jax_orchidee.sechiba.diffuco import diffuco_trans_co2_c3_pft_explicit

    data, light, area = template
    arjv, ca, salt, tide = climate
    t, pb, _, sw, qs, wind, _, _, growth = env
    values = dict(
        t2m=t,
        pb=pb,
        swdown=sw,
        qsatt=qs,
        wind=wind,
        temp_growth=growth,
        ca=ca,
        control_salinity=salt,
        control_inudate=tide,
        veget=1 - jnp.exp(-lai),
        veget_max=1.0,
        lai=lai,
        vcmax=vc,
        humrel=h,
        qsurf=q,
        qsintveg=0.0,
        qsintmax=1.0,
        vbeta23=0.0,
        q_cdrag=0.0,
        q_cdrag_pft=0.0,
    )
    if exchange is not None:
        values.update(exchange)
    inputs = dict(data, arjv=arjv, **{k: jnp.atleast_1d(v) for k, v in values.items()})
    result = diffuco_trans_co2_c3_pft_explicit(**inputs, lai_light=light).output
    if exchange is not None:
        return result.gpp[0, 0] / area, result.vbeta3[0, 0], result.rstruct[0, 0]
    return result.gpp[0, 0] / area, result.gstot_m_per_s[0, 0]


def flux_features(g, env, mc):
    """Trial regressors for effective transpiration and net entry into the soil."""
    t, _, q, sw, qs, wind, rain, lw, _ = env
    light = sw / 800
    deficit = (qs - q) * 100
    vapour = g * 1800 * 1.15 * 0.01 / (1 + 120 * g)
    x = vapour * jnp.array(
        [1.0, deficit, light, light**2, wind / 3, light * wind / 3, (lw - 400) / 50, jnp.minimum(rain * 50, 1)]
    )
    wet = jnp.clip(mc[0] - hy.USDA_MCW[1], 0, 0.05)
    y = jnp.array([rain, jnp.maximum(0.0, rain - 0.02), wet, wet * light, wet * deficit])
    return x, y


def estimate(coeff, features, rain):
    et, top = coeff
    x, y = features
    tr = jnp.maximum(0.0, x @ et)
    net = jnp.minimum(rain, y @ top)
    return tr, net


def fit(features, tr, net):
    """Small pilot using control fluxes only, without any parameter-perturbed row."""

    def solve(x, target):
        x = np.asarray(x)
        scale = np.maximum(np.linalg.norm(x, axis=0), 1e-10)
        y = x / scale
        return np.linalg.solve(y.T @ y + 1e-3 * np.eye(y.shape[1]), y.T @ target) / scale

    return solve(features[0], tr), solve(features[1], net)


def make_month(step, template, weights):
    import jax

    from .carbon_pilot import biomass
    from .feedback import canopy, feedback_day

    def advance(state, params, climate, coeff, forcing, length, intervention):
        def day(s, met):
            lai = s.carbon[0] * 0.0153

            def half(carry, item):
                env, override = item[:9], item[9:]
                soil, q = carry
                h = soil.us.sum()
                gpp, g = photo(template, env, h, lai, s.vc, climate, q)
                tr, net = estimate(coeff, flux_features(g, env, soil.mc), env[6])
                # Diagnostic only. Hold the half-hour loss constant above the
                # largest rain seen during calibration, passing excess to soil.
                rain_extra = jnp.maximum(env[6] - intervention[2], 0.0)
                net += rain_extra * (1.0 - coeff[1][0] - coeff[1][1])
                net = jnp.minimum(net, env[6])
                # Only for explicit held-flux diagnostics, never for prediction.
                net = jnp.where(intervention[0] > 0, override[0], net)
                tr = jnp.where(intervention[1] > 0, override[1], tr)
                tr = jnp.where(h > 1e-8, tr, 0.0)
                after, stress, dr, ru = step(soil, net, tr)
                err = weights @ (after.mc - soil.mc) - net + tr + dr + ru
                return (after, env[2]), jnp.array([gpp, tr, net, h, stress, dr, ru, err])

            (soil, q), frames = jax.lax.scan(half, (s.soil, s.humidity), met)
            # Trial thermal and water memories; no archived daily targets.
            air = met[:, 0].mean() - 273.15
            temp = (19 * s.temp + air) / 20
            moist = (6 * s.moist + frames[:, 4].mean()) / 7
            forcing = jnp.array([frames[:, 0].sum(), air, temp, jnp.clip(moist, 0.1, 1.0)])
            carbon, b = feedback_day(s.carbon, forcing, params[:3])
            vc = canopy(carbon, params[3])[1]
            residual = carbon[:12].sum() - s.carbon[:12].sum() - b.npp + b.turnover.sum() + b.dead.sum()
            out = dict(
                frames=frames,
                npp=b.npp,
                mass=biomass(carbon),
                residual=residual,
                mc=soil.mc,
                roots=soil.roots,
                lai=lai,
                vc=s.vc,
            )
            return Start(soil, carbon, moist, temp, vc, q), out

        def padded(s, inputs):
            met, active = inputs

            def skip(x):
                return x, dict(
                    frames=jnp.zeros((48, 8)),
                    npp=0.0,
                    mass=jnp.zeros(2),
                    residual=0.0,
                    mc=x.soil.mc,
                    roots=x.soil.roots,
                    lai=0.0,
                    vc=0.0,
                )

            return jax.lax.cond(active, lambda x: day(x, met), skip, s)

        return jax.lax.scan(padded, state, (forcing, jnp.arange(31) < length))

    return advance
