"""One-day causal interception and evaporation on prescribed physical boundaries.

The caller supplies one physical C3 canopy and the entering energy/aerodynamic
conditions. Only intercepted water is carried across the 48 source steps.
"""

from typing import NamedTuple

import jax
import jax.numpy as jnp

from jax_orchidee.sechiba import diffuco as df
from jax_orchidee.sechiba import enerbil as en


class Flux(NamedTuple):
    transpir: object
    wet: object
    bare: object
    ground: object
    store: object
    balance: object
    vbeta1: object
    vbeta2: object
    vbeta3: object
    vbeta4: object


@jax.custom_jvp
def _limited_beta(wet0, store, dt, drag, density, deficit, clipped):
    """Use the source product order, including the strict water-limit gate."""
    estimate = dt * wet0 * drag * density * deficit
    ratio = store / jnp.where(clipped, estimate, 1.0)
    return jnp.where(clipped, wet0 * ratio, wet0)


@_limited_beta.defjvp
def _limited_beta_jvp(primals, tangents):
    # On the limited branch wet0 cancels analytically. Differentiating the
    # unsimplified ratio divides by estimate**2, which vanishes numerically
    # for real, still positive stores during extended rain-free periods.
    *args, clipped = primals

    def smooth(wet0, store, dt, drag, density, deficit):
        factor = jnp.where(clipped, dt * drag * density * deficit, 1.0)
        return jnp.where(clipped, store / factor, wet0)

    _, tangent = jax.jvp(smooth, tuple(args), tangents[:-1])
    return _limited_beta(*primals), tangent


def exchange(
    site, plant, air, humrel, canopy, store, previous_rstruct, temp_sol_old, speed_drag, evap_bare_lim, energy_exchange
):
    """Run the original warm single-tile INTER -> BARE -> COMB -> interception.

    The input store and previous structural resistance are scalars. Other
    changing inputs, including every canopy leaf, contain 48 half-hours. The
    output store is after each step; pass its last value and canopy.rstruct[-1]
    into the next day. Signed water fluxes are mm per half-hour.
    """
    h, temp, drag, limit, amount = (
        jnp.asarray(x, dtype=jnp.float64) for x in (humrel, temp_sol_old, speed_drag, evap_bare_lim, energy_exchange)
    )
    if any(
        x.shape != (48,)
        for x in (
            h,
            temp,
            drag,
            limit,
            amount,
            air.qair,
            air.pb,
            air.temp_air,
            air.precip_rain,
            canopy.resistance,
            canopy.rstruct,
            canopy.assimilate,
        )
    ):
        raise ValueError("expected 48 half-hour inputs")
    if jnp.shape(store) != () or jnp.shape(previous_rstruct) != ():
        raise ValueError("store and previous structural resistance must be scalar")
    veg = plant.veget
    vmax = site.heat.veget_max[0, 1]
    cap = site.water.interception_capacity * veg * plant.lai
    qsatt = df.diffuco_qsatt_explicit(temp_sol=temp, pb=air.pb)
    rho = en.sechiba_air_density_from_pb_temp_air(air.pb, air.temp_air)
    c = 1.0 / (1.0 + drag * (site.exchange.parameters["rveg_pft"] * canopy.resistance))
    c = jnp.where(canopy.assimilate, c, 0.0)
    old_r = jnp.concatenate((jnp.reshape(previous_rstruct, (1,)), canopy.rstruct[:-1]))

    def step(old_store, item):
        hh, q, tair, sat, density, vdrag, barelim, energy, resistance, conduct, active, rain = item
        safe_cap = jnp.where(cap > df.MIN_SECHIBA, cap, 1.0)
        # Preserve the scalar x/x identity at exact saturation and its tangent.
        fraction = jnp.where(
            (cap > df.MIN_SECHIBA) & (old_store == cap), 1.0 + (old_store - cap) / safe_cap, old_store / safe_cap
        )
        z = jnp.where(cap > df.MIN_SECHIBA, jnp.maximum(0.0, fraction), 0.0)
        wet_active = (veg > df.MIN_SECHIBA) & (old_store > 0.0)
        wet0 = jnp.where(wet_active, veg * z / (1.0 + vdrag * resistance), 0.0)
        estimate = site.exchange.dt * wet0 * vdrag * density * (sat - q)
        limit_active = wet_active & (estimate > 0.0)
        ratio = jnp.where(limit_active, old_store / jnp.where(limit_active, estimate, 1.0), 0.0)
        clipped = limit_active & (ratio < 1.0)
        beta2 = _limited_beta(wet0, old_store, site.exchange.dt, vdrag, density, sat - q, clipped)
        transfer = jnp.where(clipped & (hh >= df.MIN_SECHIBA), jnp.maximum(wet0 - beta2, 0.0), 0.0)
        beta3 = vmax * (1.0 - z) * conduct + jnp.minimum(transfer, vmax * z * conduct)
        beta3 = jnp.where(active & (hh >= df.MIN_SECHIBA), beta3, 0.0)

        def pair(x):
            return jnp.stack((jnp.zeros_like(x), x))[None, :]

        b2, b3, mv = pair(beta2), pair(beta3), pair(vmax)
        b4 = df.diffuco_bare_cwrr_beta(jnp.atleast_1d(barelim), b2, b3, mv)
        comb = df.diffuco_comb_explicit(
            humrel=pair(hh),
            qair=jnp.atleast_1d(q),
            temp_air=jnp.atleast_1d(tair),
            qsatt=jnp.atleast_1d(sat),
            veget=pair(veg),
            veget_max=mv,
            lai=pair(plant.lai),
            tot_bare_soil=jnp.atleast_1d(1.0 - veg),
            vbeta1=jnp.zeros(1, dtype=h.dtype),
            vbeta2=b2,
            vbeta3=b3,
            vbeta4=b4.vbeta4,
            vbeta4_pft=b4.vbeta4_pft,
            qsintmax=pair(cap),
        )
        x = (1.0 - comb.vbeta1[0]) * energy
        wet, bare, tr = x * comb.vbeta2[0, 1], x * comb.vbeta4[0], x * comb.vbeta3[0, 1]
        work = old_store - wet
        work = work + veg * (1.0 - site.water.throughfall) * rain
        new = jnp.minimum(work, cap)
        ground = veg * site.water.throughfall * rain + work - new + (1.0 - veg) * rain
        balance = new - old_store + wet + ground - rain
        return new, Flux(
            tr, wet, bare, ground, new, balance, comb.vbeta1[0], comb.vbeta2[0, 1], comb.vbeta3[0, 1], comb.vbeta4[0]
        )

    _, out = jax.lax.scan(
        step,
        jnp.asarray(store),
        (h, air.qair, air.temp_air, qsatt, rho, drag, limit, amount, old_r, c, canopy.assimilate, air.precip_rain),
    )
    return out
