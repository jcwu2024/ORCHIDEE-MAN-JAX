"""D16 warm mineral closure. Only the two storage integrals and the retained
branch rules are hard constraints. This is not a refit of the CWRR solver.
"""

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax.experimental import checkify

from jax_orchidee.sechiba import hydrol as hy
from jax_orchidee.sechiba import thermosoil as th

from .. import d15_prefix, multisoil_net
from .. import daily_boundary as net
from ..water_ledger import weights

WARM = th.ZERO_CELSIUS + th.FR_DT / 2


class Boundary(NamedTuple):
    mc: object
    roots: object
    us: object
    store: object
    ptn: object
    surface: object
    humrel: object
    qsurf: object


class Exchange(NamedTuple):
    end: Boundary
    fields: net.Fields
    surface: object
    flux: object
    routes: object
    residuals: object
    limited: object


def initialize(seed=101):
    """No hidden, recurrent, initial-state or station-specific trainable parameters."""
    rng = np.random.default_rng(seed)

    def layer(n, m, gain=1.0):
        return rng.normal(size=(n, m)) * (gain / np.sqrt(n)), np.zeros(m)

    width = 128
    p = dict(
        stem=layer(13, 24),
        temporal=tuple(layer(48, 24, 0.65) for _ in net.LAGS),
        attention=layer(24, net.HEADS),
        intraday=(layer(24, 72)[0], layer(24, 24, 0.1)[0]),
        dawn=layer(24 * net.HEADS + 8 + 9 + 3 * 11 + 32 + 4, width),
        refine=layer(width, width, 0.65),
        daily=layer(width, 64, 0.15),
        condition=layer(width, 48),
        local=layer(24, 48),
        emit=layer(48, 7 + 11 + 11, 0.12),
    )
    return jax.tree.map(jnp.asarray, p)


def decode(p, site, state, day):
    b = state.boundary
    canopy = net.dawn(site, state.plant, state.inundation, day.new_year)
    entry = jnp.stack([b.store, (b.surface - 298.15) / 10.0, b.humrel, b.qsurf / 0.02])
    inputs = jnp.concatenate(
        (
            day.code.summary,
            canopy,
            multisoil_net.features(site.heat.njsc),
            b.mc,
            b.roots,
            b.us,
            (b.ptn - 298.15) / 10.0,
            entry,
        )
    )
    x = jnp.tanh(net.dense(p["dawn"], inputs))
    x = (x + jnp.tanh(net.dense(p["refine"], x))) * (0.5**0.5)
    rows = jnp.tanh(net.dense(p["condition"], x) + net.dense(p["local"], day.code.rows))
    return net.dense(p["daily"], x), net.dense(p["emit"], rows)


def reservoir(initial, increments, floor, cap):
    """Exact clipped walk via composition of maps x -> clip(x+d, l, h).

    Composition respects temporal order. The two returned corrections are the
    unmet sink and overflow at each interval, in mm. No clipping of the ledger.
    """

    def compose(a, b):
        da, la, ha = a
        db, lb, hb = b
        return da + db, jnp.clip(la + db, lb, hb), jnp.clip(ha + db, lb, hb)

    d, low, high = jax.lax.associative_scan(
        compose, (increments, jnp.full_like(increments, floor), jnp.full_like(increments, cap))
    )
    end = jnp.clip(initial + d, low, high)
    before = jnp.concatenate((initial[None], end[:-1]))
    attempted = before + increments
    return end, jnp.maximum(floor - attempted, 0.0), jnp.maximum(attempted - cap, 0.0)


def profile(preferred, volume, dh, residual, saturated):
    """Distribute withdrawals by available water and inflow by empty pore space.

    Compute a separate constrained profile at every half-hour end. The volume
    already includes the proposed external fluxes. No residual outlet is fitted.
    """
    depth = dh.sum()
    free = saturated - residual
    x = jnp.clip(preferred - residual, 0.0, free)
    water = jnp.maximum(volume[:, None] - residual * depth, 0.0)
    current = jnp.sum(x * dh, axis=-1, keepdims=True)
    gap = free * depth - current
    drained = x * (water / jnp.where(current > 0, current, 1.0))
    filled = x + (free - x) * ((water - current) / jnp.where(gap > 0, gap, 1.0))
    normal = residual + jnp.where(water <= current, drained, filled)
    return jnp.where(volume[:, None] < residual * depth, volume[:, None] / depth, normal)


def diagnose(dz, roots, mc, raw):
    """Admitted mineral, warm, legacy stress branch. HYDROL 6473–6673.

    Nodal water is not layer moisture. Retain the source layer integration,
    wilting threshold, tree support history, dry carry and 0.8 stress factor.
    """
    _, _, _, mcr, mcs, mcf, mcw, _, _ = raw

    def uniform(value):
        return hy.hydrol_layer_moisture_content(jnp.full_like(roots, value), dz)

    sm = hy.hydrol_layer_moisture_content(mc, dz)
    wilt, field, sat = uniform(mcw), uniform(mcf), uniform(mcs)
    above = sm - wilt
    growth_profile = jnp.clip(above * (field - wilt) / (field - wilt) ** 2, 0.0, 1.0)
    soil_wet = jnp.clip(above * (sat - wilt) / (sat - wilt) ** 2, 0.0, 1.0)
    wetness = jnp.clip(soil_wet * ((mcs - mcw) / (mcf - mcw)), 0.0, 1.0)
    # Uniform under-residual profiles are below wilting for all admitted textures.
    under = jnp.all(mc < mcr, axis=-1)
    wetness = jnp.where(under[:, None], 0.0, wetness)
    final, h, growth, _, _ = d15_prefix.uptake(roots, above, growth_profile)
    us = final * jnp.clip(growth_profile[-1] / 0.8, 0.0, 1.0).at[0].set(0.0)
    return final, us, h, growth, wetness


def hydrology(site, state, air, y):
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
    wet_demand = plant.veget * (solar * jax.nn.sigmoid(y[:, 2] - 0.9) + 0.02 * jnp.tanh(y[:, 2]))
    store, unpaid, spill = reservoir(b.store, intercepted - wet_demand, jnp.minimum(b.store, 0.0), cap)
    wet = wet_demand - unpaid
    ground = rain - intercepted + spill

    start = jnp.dot(b.mc, dh)
    runoff = ground * jax.nn.sigmoid(y[:, 3] - 3.0)
    bottom = jnp.clip((b.mc[-1] - mcw) / (mcs - mcw), 0.0, 1.0)
    drain = (0.35 * bottom**3 + 0.30 * ground) * jax.nn.sigmoid(y[:, 4] - 0.6)
    # Explicit dawn supply conditions the learned withdrawal and the profile.
    stress = jnp.clip((b.mc[:5].mean() - mcr) / (mcf - mcr), 0.0, 1.0)
    access = plant.veget * b.us.sum() + (1.0 - plant.veget) * stress
    demand = solar * jax.nn.sigmoid(y[:, 5] - 0.15) * (0.15 + 0.85 * access) + 0.025 * jnp.tanh(y[:, 5])
    lower = jnp.minimum(start, mcr * dh.sum())
    volume, unmet, overflow = reservoir(start, ground - runoff - drain - demand, lower, mcs * dh.sum())
    runoff = runoff + overflow
    evaporation = demand - jnp.maximum(unmet - drain, 0.0)
    drain = jnp.maximum(drain - unmet, 0.0)

    # A bounded tilt relative to the dawn profile, with a depth-dependent rate.
    # Each row is diagnosed at its OWN water volume, including partial rainfall.
    dt = jnp.arange(1, 49, dtype=b.mc.dtype)[:, None] / 48.0
    rate = 1.0 / (1.0 + cfg.zz / 120.0)
    mean = volume[:, None] / dh.sum()
    departure = b.mc - start / dh.sum()
    desired = mean + (1.0 - 0.12 * dt * rate) * departure + (mcs - mcr) * rate * jnp.tanh(y[:, 7:18]) * dt
    mc = profile(desired, volume, dh, mcr, mcs)
    roots, us, h, growth, moisture = diagnose(cfg.dz, b.roots, mc, raw)
    # The source inlet, not the new supply, determines whether roots can pay.
    # This partitions a learned total, not 11 independently solved Richards sinks.
    inlet = jnp.concatenate((b.humrel[None], h[:-1]))
    share = jax.nn.sigmoid(y[:, 6] + 1.0) * plant.veget * jnp.minimum(inlet, 1.0)
    transpiration = jnp.where((inlet > 1e-8) & (plant.lai > 0), share * evaporation, 0.0)
    flux = jnp.stack((wet, evaporation - transpiration, transpiration), axis=-1)
    routes = jnp.stack((runoff, drain), axis=-1)

    def change(initial, end):
        return end - jnp.concatenate((initial[None], end[:-1]))

    canopy = change(b.store, store) + wet + ground - rain
    soil = change(start, mc @ dh) + flux[:, 1:].sum(-1) + routes.sum(-1) - ground
    ledger = jnp.dot(mc[-1] - b.mc, dh) + store[-1] - b.store + flux.sum() + routes.sum() - rain.sum()
    errors = jnp.stack([jnp.max(jnp.abs(canopy)), jnp.max(jnp.abs(soil)), jnp.abs(ledger)])
    checkify.check(jnp.all(errors < 1e-8), "D16 water balance")
    checkify.check(jnp.all(mc > 0) & jnp.all(mc <= mcs + 1e-12) & jnp.all(routes >= -1e-12), "water capacity")
    checkify.check(
        jnp.all(roots >= 0)
        & (jnp.abs(roots.sum() - 1) < 1e-8)
        & jnp.all((b.roots != 0) | (roots == 0))
        & (jnp.abs(us.sum() - h[-1]) < 1e-10),
        "roots or supply",
    )
    return (mc[-1], roots, us, store[-1]), h, growth, moisture, flux, routes.sum(0), errors, (unmet > 1e-10).sum()


def exchange(p, norm, site, state, day):
    """One physical state at dawn. Half-hour fields are diagnosed before STOMATE."""
    daily, y = decode(p, site, state, day)
    air, b = day.air, state.boundary
    water, h, growth, moisture, flux, routes, errors, limited = hydrology(site, state, air, y)
    surface = air.temp_air + 0.004 * air.swdown + 9.0 * jnp.tanh(y[:, 0])
    q = air.qair + norm.humidity.inverse(y[:, 1])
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
        (jnp.min(surface) > th.ZERO_CELSIUS)
        & (jnp.min(temp) > WARM)
        & (jnp.min(ptn) > WARM)
        & jnp.all(jnp.isfinite(ptn))
        & jnp.all(jnp.isfinite(surface))
        & jnp.all(jnp.isfinite(q))
        & (q.min() >= 0),
        "thermal or humidity domain at {clock}",
        clock=day.end_clock,
    )
    boundary = Boundary(*water, ptn, surface[-1], h[-1], q[-1])
    fields = net.Fields(h, q, growth, temp, moisture)
    return Exchange(boundary, fields, surface, flux, routes, errors, limited)
