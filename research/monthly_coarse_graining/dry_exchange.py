"""Warm canopy exchange coupled to a signed, scalar soil-water ledger."""

from typing import NamedTuple

import jax
import jax.numpy as jnp

from jax_orchidee.sechiba import diffuco as df
from jax_orchidee.sechiba import enerbil as en

from .compact_water import WaterState, split_evaporation
from .flux_day import Flux, _limited_beta


class DryExchange(NamedTuple):
    flux: Flux
    ae: object
    uptake: object
    soil_mm: object
    runoff: object
    drainage: object
    under: object
    humrel: object
    active: object
    rstruct: object


def exchange(
    site,
    plant,
    air,
    humrel,
    canopy,
    store,
    previous_rstruct,
    temp_sol_old,
    speed_drag,
    evap_bare_lim,
    energy_exchange,
    ae,
    soil_mm,
    discharge,
    *,
    restrict=True,
):
    """Close INTER/BARE/COMB, interception, and a signed scalar soil ledger.

    ``discharge(i, available)`` returns (runoff, drainage, under) for the
    current step. All outputs carry 48 source steps. The first step consumes
    the caller's inlet values exactly; subsequent inlets can close according
    to the preceding step's under-residual flag. The actual structural
    resistance, interception store, actual bare evaporation, and soil total
    are passed between half-hours. Pass their last values to the next day.

    The source warm flux order follows ``flux_day.exchange``. The scalar
    soil total and discharge are provided by the surrounding research model.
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
    initial = tuple(jnp.asarray(x, dtype=h.dtype) for x in (store, previous_rstruct, ae, soil_mm))
    if any(x.shape != () for x in initial):
        raise ValueError("store, previous structural resistance, ae and soil total must be scalar")

    veg = plant.veget
    vmax = site.heat.veget_max[0, 1]
    cap = site.water.interception_capacity * veg * plant.lai
    qsatt = df.diffuco_qsatt_explicit(temp_sol=temp, pb=air.pb)
    rho = en.sechiba_air_density_from_pb_temp_air(air.pb, air.temp_air)
    conductance = 1.0 / (1.0 + drag * (site.exchange.parameters["rveg_pft"] * canopy.resistance))
    conductance = jnp.where(canopy.assimilate, conductance, 0.0)
    constant_rstruct = jnp.asarray(site.exchange.parameters["rstruct_const"], dtype=h.dtype).reshape(())

    def step(carry, item):
        old_store, old_rstruct, old_ae, old_soil, old_under = carry
        i, hh, q, tair, sat, density, vdrag, barelim, energy, new_rstruct, conduct, active, rain = item
        # HYDROL exits determine the *next* DIFFUCO input. The initial flag is
        # false, so the supplied day-entry gate is always used on step zero.
        closed = restrict & old_under
        hh = jnp.where(closed, 0.0, hh)
        barelim = jnp.where(closed, 0.0, barelim)
        active = active & ~closed
        conduct = jnp.where(closed, 0.0, conduct)
        new_rstruct = jnp.where(closed, constant_rstruct, new_rstruct)

        # Same scalar INTER algebra and product order as flux_day.exchange.
        safe_cap = jnp.where(cap > df.MIN_SECHIBA, cap, 1.0)
        fraction = jnp.where(
            (cap > df.MIN_SECHIBA) & (old_store == cap), 1.0 + (old_store - cap) / safe_cap, old_store / safe_cap
        )
        z = jnp.where(cap > df.MIN_SECHIBA, jnp.maximum(0.0, fraction), 0.0)
        wet_active = (veg > df.MIN_SECHIBA) & (old_store > 0.0)
        wet0 = jnp.where(wet_active, veg * z / (1.0 + vdrag * old_rstruct), 0.0)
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
        new_store = jnp.minimum(work, cap)
        ground = veg * site.water.throughfall * rain + work - new_store + (1.0 - veg) * rain
        balance = new_store - old_store + wet + ground - rain
        flux = Flux(
            tr,
            wet,
            bare,
            ground,
            new_store,
            balance,
            comb.vbeta1[0],
            comb.vbeta2[0, 1],
            comb.vbeta3[0, 1],
            comb.vbeta4[0],
        )

        # HYDROL distributes the actual signed evaporation and uptake before
        # settling the scalar soil ledger. Do not clip the total or fluxes.
        actual_ae = split_evaporation(WaterState(None, None, barelim, old_ae), bare, 1.0 - veg)
        uptake = jnp.where(hh > 1e-8, tr, 0.0)
        available = old_soil + ground - actual_ae - uptake
        runoff, drainage, under = discharge(i, available)
        under = jnp.asarray(under, dtype=bool)
        new_soil = available - runoff - drainage
        out = DryExchange(flux, actual_ae, uptake, new_soil, runoff, drainage, under, hh, active, new_rstruct)
        return (new_store, new_rstruct, actual_ae, new_soil, under), out

    _, out = jax.lax.scan(
        step,
        (*initial, jnp.asarray(False)),
        (
            jnp.arange(48, dtype=jnp.int32),
            h,
            air.qair,
            air.temp_air,
            qsatt,
            rho,
            drag,
            limit,
            amount,
            canopy.rstruct,
            conductance,
            canopy.assimilate,
            air.precip_rain,
        ),
    )
    return out
