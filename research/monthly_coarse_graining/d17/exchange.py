"""Neural water/temperature controls with explicit stores. D16 interfaces plus ice and snow."""

from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax.experimental import checkify

from jax_orchidee.sechiba import diffuco as df
from jax_orchidee.sechiba import hydrol as hy
from jax_orchidee.sechiba import thermosoil as th

from .. import daily_boundary as net
from .. import multisoil_net
from ..d16.exchange import Exchange, diagnose, intercept, partition, profile, reservoir, surface_front
from ..water_ledger import weights
from .network import decode


class Boundary(NamedTuple):
    mc: object
    roots: object
    us: object
    store: object
    ptn: object
    surface: object
    humrel: object
    qsurf: object
    liquid: object
    frozen: object
    snow: object


def snow_balance(initial, solid, surface, shortwave):
    """Lightweight SWE approximation, not the native layer/enthalpy solver.

    Use a degree-day melt potential (3 mm/K/day) from learned skin temperature.
    Below freezing allocate at most 10% of incoming SW to sublimation.
    Only liquid melt enters the soil, downstream of rain interception.
    """
    demand = 3.0 / 48 * jnp.maximum(surface - th.ZERO_CELSIUS, 0.0)
    sublimation = jnp.where(surface <= th.ZERO_CELSIUS, 0.1 * shortwave * 1800 / 2.834e6, 0.0)

    def step(old, item):
        incoming, m, s = item
        available = old + incoming
        melt = jnp.minimum(available, m)
        sub = jnp.minimum(available - melt, s)
        after = available - melt - sub
        return after, (melt, sub, after - old + melt + sub - incoming)

    end, (melt, sub, residual) = jax.lax.scan(step, initial, (solid, demand, sublimation), unroll=4)
    return end, melt, sub, jnp.max(jnp.abs(residual))


def hydrology(site, state, air, y, surface, melt, temp):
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
    desired = prior + (mcs - mcr) * rate * jnp.tanh(y[:, 7:18])
    mc = profile(desired, volume, dh, mcr, mcs)
    # Total stays on the water ledger. Phase here is a learned-temperature closure;
    # HYDROL retains the residual-water floor in the mineral liquid partition.
    frozen = jnp.clip((th.ZERO_CELSIUS + th.FR_DT / 2 - temp) / th.FR_DT, 0.0, 1.0)
    liquid = hy.hydrol_mc_to_mcl(mc, frozen, mcr)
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
    )


def exchange(p, norm, site, state, day):
    """One physical state at dawn. Half-hour fields are diagnosed before STOMATE."""
    daily, y = decode(p, site, state, day)
    air, b = day.air, state.boundary
    surface = air.temp_air + 0.004 * air.swdown + 9.0 * jnp.tanh(y[:, 0])
    # Smooth positivity with a 10^-4 kg/kg transition near zero.
    q = 1e-4 * jax.nn.softplus((air.qair + norm.humidity.inverse(y[:, 1])) / 1e-4)
    # Relaxation to a learned thermal forcing with depth-varying response.
    # The first 11 levels carry a subdaily anomaly that vanishes at day end.
    z = site.heat.znt
    rate = jax.nn.sigmoid(daily[:32] + 1.0) / (1.0 + (z / 0.24) ** 2)
    ptn = b.ptn + rate * (surface.mean() + 9.0 * jnp.tanh(daily[32:]) - b.ptn)
    dt = jnp.arange(1, 49, dtype=ptn.dtype)[:, None] / 48.0
    anomaly = surface - surface[-1]
    oscillation = anomaly[:, None] + 6.0 * (jnp.tanh(y[:, 18:]) - jnp.tanh(y[-1, 18:]))
    temp = (1.0 - dt) * b.ptn[:11] + dt * ptn[:11] + jnp.exp(-z[:11] / 0.09) * oscillation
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
    snow, melt, sub, ice_residual = snow_balance(b.snow, day.snowfall, surface, air.swdown)
    water, liquid, frozen, h, growth, moisture, flux, routes, errors, limited = hydrology(
        site, state, air, y, surface, melt, temp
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
    return Exchange(boundary, fields, surface, flux, routes, errors, limited)
