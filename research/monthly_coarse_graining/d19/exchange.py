"""D19 uses one ledger and one correction of two internal codes before the single carbon step.

The unchanged water budget/thermal lines follow d17.exchange (1040c792). First-pass
roots are discarded. Only final fluxes, residuals and the final column leave the day.
"""

import jax
import jax.numpy as jnp
from jax.experimental import checkify

from jax_orchidee.sechiba import diffuco as df
from jax_orchidee.sechiba import hydrol as hy
from jax_orchidee.sechiba import thermosoil as th

from .. import d15_prefix, multisoil_net
from .. import daily_boundary as net
from ..d16.exchange import Exchange, diagnose, intercept, partition, profile, reservoir, surface_front
from ..d17.c_config import SCALE
from ..d17.exchange import Boundary, snow_balance
from ..root_replay import PCENT
from ..water_ledger import weights
from .network import decode


def supplies(entering, wet, amount):
    """d15_prefix.uptake with each post-step weight exposed. HYDROL 6584–6673."""
    profile = jnp.where(wet > 0, amount, 0.0)
    stress = jnp.clip(profile / PCENT, 0.0, 1.0).at[:, 0].set(0.0)
    live = d15_prefix.support(jnp, entering, stress > 0)
    candidate = jnp.where(live, stress, 0.0)
    total = candidate.sum(-1)
    valid = total > 0.0
    weights = candidate / jnp.where(valid, total, 1.0)[:, None]
    last = jax.lax.cummax(jnp.where(valid, jnp.arange(1, 49, dtype=jnp.int32), 0))
    after = jnp.concatenate((entering[None], weights), axis=0)[last]

    checkify.check(
        jnp.all((candidate == 0.0) | (weights > 0.0)) & jnp.all(jnp.isfinite(profile)),
        "roots or supply: first profile",
    )
    return after, after * stress


def provisional(dz, roots, liquid, raw):
    """The input margin keeps the sign; the stress uses the native clipped profile."""
    mcf, mcw = raw[5:7]
    sm = hy.hydrol_layer_moisture_content(liquid, dz)
    wilt = hy.hydrol_layer_moisture_content(jnp.full_like(roots, mcw), dz)
    field = hy.hydrol_layer_moisture_content(jnp.full_like(roots, mcf), dz)
    checkify.check(jnp.all(field > wilt), "invalid field and wilt")
    wet = sm - wilt
    amount = jnp.clip(wet * (field - wilt) / (field - wilt) ** 2, 0.0, 1.0)
    after, us = supplies(roots, wet, amount)
    return wet / (field - wilt), after, us


def refine_codes(layers, rows, margin, us, qcode, troot):
    x = jnp.concatenate((rows, margin, us / SCALE["us"], qcode[:, None], ((troot - 298.15) / 10.0)[:, None]), axis=1)
    if x.shape != (48, 120):
        raise ValueError("feedback width")
    checkify.check(jnp.isfinite(x).all(), "roots or supply: nonfinite feedback features")
    return net.dense(layers[1], jnp.tanh(net.dense(layers[0], x)))


def hydrology(site, state, air, y, surface, melt, temp, rows, layers, *, trace=False):
    """Learn the flux magnitudes and redistribution. Carry the two real stores.

    The canopy receives the same intercepted rain and has the same upper bound
    as hydrol_canop (4992–5117). A signed inherited deficit is admitted. The
    learned surface demand is capped at available water before root partition.
    """
    b, plant, cfg = state.boundary, state.plant, site.water
    dh = weights(cfg.dz)
    raw = multisoil_net.properties(site.heat.njsc)
    mcr, mcs, mcf, mcw = raw[3:7]
    rain = air.precip_rain  # DIM2 mm per interval. No multiplication by 1800.
    solar = 1800.0 * air.swdown / 2.45e6  # demand scale only, not an energy closure
    intercepted = plant.veget * (1.0 - cfg.throughfall) * rain
    cap = cfg.interception_capacity * plant.veget * plant.lai
    # diffuco_main 644–646 and diffuco_comb 3137–3240 use the previous
    # surface temperature (not air or the newly predicted end temperature).
    entering_surface = jnp.concatenate((b.surface[None], surface[:-1]))
    dew = df.diffuco_qsatt_explicit(temp_sol=entering_surface, pb=air.pb) < air.qair
    # Replace the energy solve by a learned departure from a limited demand.
    # Only the pre-energy reference is storage-limited (diffuco_inter 1496–1537).
    demand0 = solar * plant.veget * jax.nn.sigmoid(y[:, 2] - 0.9)
    correction = 0.15 * plant.veget * y[:, 2]
    fraction = (demand0 + correction) / jnp.maximum(jnp.maximum(cap, demand0), 1e-8)
    dew_flux = df.diffuco_dew_vegetation_coefficient(plant.lai) * (demand0 + correction)
    store, wet, spill = intercept(b.store, cap, intercepted, fraction, dew, dew_flux)
    through = rain - intercepted + spill
    ground = through + melt

    start = jnp.dot(b.mc, dh)
    runoff = ground * jax.nn.sigmoid(y[:, 3] - 3.0)
    bottom = jnp.clip((b.mc[-1] - mcw) / (mcs - mcw), 0.0, 1.0)
    drain = (0.35 * bottom**3 + 0.30 * ground) * jax.nn.sigmoid(y[:, 4] - 0.6)
    # Explicit dawn supply conditions the learned withdrawal and the profile.
    stress = jnp.clip((b.liquid[:5].mean() - mcr) / (mcf - mcr), 0.0, 1.0)
    access = plant.veget * b.us.sum() + (1.0 - plant.veget) * stress
    demand = solar * jax.nn.sigmoid(y[:, 5] - 0.15) * (0.15 + 0.85 * access) + 0.15 * y[:, 5]
    lower = jnp.minimum(start, mcr * dh.sum())
    volume, unmet, overflow = reservoir(start, ground - runoff - drain - demand, lower, mcs * dh.sum())
    runoff = runoff + overflow
    evaporation = demand - jnp.maximum(unmet - drain, 0.0)
    drain = jnp.maximum(drain - unmet, 0.0)

    # Use actual dawn uptake weights as a spatial prior. For each prefix
    # account for surface input and bottom drainage before learned redistribution.
    # The two-metre average is a poor proxy for wetting the ~1 mm surface node.
    entry_fraction = partition(plant.veget, plant.lai, b.humrel, dew, y[:, 6])
    transpired = evaporation * entry_fraction
    sink = jnp.cumsum(transpired)[:, None] * (b.us / jnp.where(b.humrel > 1e-8, b.humrel, 1.0))
    top = jnp.cumsum(ground - runoff - (evaporation - transpired))
    net = surface_front(top, (b.mc - mcr) * dh, (mcs - b.mc) * dh) - sink
    net = net.at[:, -1].add(-jnp.cumsum(drain))
    prior = hy.hydrol_layer_moisture_content(b.mc + net / dh, cfg.dz) / dh
    rate = 1.0 / (1.0 + cfg.zz / 120.0)

    def distribute(code):
        desired = prior + (mcs - mcr) * rate * jnp.tanh(code)
        return profile(desired, volume, dh, mcr, mcs)

    first = distribute(y[:, 7:18])
    # Total stays on the water ledger. Phase here is a learned-temperature closure;
    # HYDROL retains the residual-water floor in the mineral liquid partition.
    frozen = jnp.clip((th.ZERO_CELSIUS + th.FR_DT / 2 - temp) / th.FR_DT, 0.0, 1.0)
    first_liquid = hy.hydrol_mc_to_mcl(first, frozen, mcr)
    margin, after0, us0 = provisional(cfg.dz, b.roots, first_liquid, raw)
    delta = refine_codes(layers, rows, margin, us0, y[:, 1], temp @ site.geometry.root_weights)
    checkify.check(jnp.isfinite(delta).all(), "roots or supply: nonfinite correction")
    mc = distribute(y[:, 7:18] + delta[:, :11])
    liquid = hy.hydrol_mc_to_mcl(mc, frozen, mcr)
    q_code = y[:, 1] + delta[:, 11]
    # Diagnostic arrays are only retained by the small zero/control harness.
    detail = (
        dict(
            first=first,
            first_liquid=first_liquid,
            margin=margin,
            after=after0,
            us=us0,
            volume=volume,
            mc=mc,
            liquid=liquid,
            delta=delta,
            y=y,
            dew=dew,
        )
        if trace
        else None
    )
    roots, us, h, growth, moisture = diagnose(cfg.dz, b.roots, liquid, raw)
    # The source inlet, not the new supply, determines whether roots can pay.
    # This partitions a learned total, not 11 independently solved Richards sinks.
    inlet = jnp.concatenate((b.humrel[None], h[:-1]))
    share = partition(plant.veget, plant.lai, inlet, dew, y[:, 6])
    transpiration = share * evaporation
    flux = jnp.stack((wet, evaporation - transpiration, transpiration), axis=-1)
    routes = jnp.stack((runoff, drain), axis=-1)

    def change(initial, end):
        return end - jnp.concatenate((initial[None], end[:-1]))

    canopy = change(b.store, store) + wet + through - rain
    soil = change(start, mc @ dh) + flux[:, 1:].sum(-1) + routes.sum(-1) - ground
    ledger = jnp.dot(mc[-1] - b.mc, dh) + store[-1] - b.store + flux.sum() + routes.sum() - rain.sum() - melt.sum()
    errors = jnp.stack([jnp.max(jnp.abs(canopy)), jnp.max(jnp.abs(soil)), jnp.abs(ledger)])
    checkify.check(jnp.all(errors < 1e-8), "D17 water balance")
    checkify.check(jnp.all(mc > 0) & jnp.all(mc <= mcs + 1e-12) & jnp.all(routes >= -1e-12), "water capacity")
    checkify.check(
        jnp.all(roots >= 0)
        & (jnp.abs(roots.sum() - 1) < 1e-8)
        & jnp.all((b.roots != 0) | (roots == 0))
        & (jnp.abs(us.sum() - h[-1]) < 1e-10),
        "roots or supply",
    )
    return (
        (mc[-1], roots, us, store[-1]),
        liquid[-1],
        frozen[-1],
        h,
        growth,
        moisture,
        flux,
        routes.sum(0),
        errors,
        (unmet > 1e-10).sum(),
        q_code,
        detail,
    )


def exchange(p, norm, site, state, day, *, trace=False):
    """One physical state at dawn. Half-hour fields are diagnosed before STOMATE."""
    daily, y, rows = decode(p, site, state, day)
    air, b = day.air, state.boundary
    surface = air.temp_air + 0.004 * air.swdown + 9.0 * jnp.tanh(y[:, 0])
    # Relaxation to a learned thermal forcing with depth-varying response.
    # The first 11 levels carry a subdaily anomaly that vanishes at day end.
    z = site.heat.znt
    rate = jax.nn.sigmoid(daily[:32] + 1.0) / (1.0 + (z / 0.24) ** 2)
    ptn = b.ptn + rate * (surface.mean() + 9.0 * jnp.tanh(daily[32:]) - b.ptn)
    dt = jnp.arange(1, 49, dtype=ptn.dtype)[:, None] / 48.0
    anomaly = surface - surface[-1]
    oscillation = anomaly[:, None] + 6.0 * (jnp.tanh(y[:, 18:]) - jnp.tanh(y[-1, 18:]))
    temp = (1.0 - dt) * b.ptn[:11] + dt * ptn[:11] + jnp.exp(-z[:11] / 0.09) * oscillation
    snow, melt, sub, ice_residual = snow_balance(b.snow, day.snowfall, surface, air.swdown)
    water, liquid, frozen, h, growth, moisture, flux, routes, errors, limited, q_code, detail = hydrology(
        site, state, air, y, surface, melt, temp, rows, p["correction"], trace=trace
    )
    q = 1e-4 * jax.nn.softplus((air.qair + norm.humidity.inverse(q_code)) / 1e-4)
    checkify.check(
        (jnp.min(surface) > 0)
        & (jnp.min(temp) > 0)
        & (jnp.min(ptn) > 0)
        & jnp.all(jnp.isfinite(temp))
        & jnp.all(jnp.isfinite(ptn))
        & jnp.all(jnp.isfinite(surface))
        & jnp.all(jnp.isfinite(q))
        & (q.min() >= 0),
        "thermal or humidity domain at {clock}",
        clock=day.end_clock,
    )
    total = (
        jnp.dot(water[0] - b.mc, weights(site.water.dz))
        + water[-1]
        - b.store
        + snow
        - b.snow
        + sub.sum()
        + flux.sum()
        + routes.sum()
        - air.precip_rain.sum()
        - day.snowfall.sum()
    )
    errors = jnp.append(errors, jnp.stack((ice_residual, jnp.abs(total))))
    checkify.check(
        jnp.all(errors < 1e-8) & (snow >= 0) & jnp.all(liquid > 0) & jnp.all(liquid <= water[0] + 1e-12),
        "ice / total water",
    )
    boundary = Boundary(*water, ptn, surface[-1], h[-1], q[-1], liquid, frozen, snow)
    fields = net.Fields(h, q, growth, temp, moisture)
    result = Exchange(boundary, fields, surface, flux, routes, errors, limited)
    return (result, detail) if trace else result
