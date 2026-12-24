"""A standalone daily PFT14 column with causal subdaily water, heat and carbon.

The first axis of Days is calendar days. The second has exactly 48 DIM2
intervals. Every feedback after the initial checkpoint comes from this scan.
Parameter order and units are the four physical run.def values, not offsets.
"""

from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax.experimental import checkify

from . import compact_carbon as carbon
from . import compact_energy as energy
from . import compact_exchange as exchange
from . import compact_heat as heat
from . import compact_safe_c3
from . import compact_surface as surface
from . import compact_water as water
from . import water_decoder as decoder
from .compact_prepare import Column, Fast, moisture, reset


class Ledger(NamedTuple):
    soil: object
    canopy: object
    evaporation: object
    energy: object
    water_available: object
    active_roots: object
    heat_min: object
    runoff: object
    drainage: object


class Daily(NamedTuple):
    obs: object
    carbon: object
    ledger: object
    roots: object
    moisture: object
    temperature: object
    inundation: object
    clock: object


def exchange_step(site, plant, old, air, inundation):
    s = old.surface
    a = exchange.aerodynamics(
        site.exchange,
        exchange.AeroInputs(
            air.u,
            air.v,
            air.zlev,
            air.zlevuv,
            s.z0m[0],
            s.z0h[0],
            s.roughheight[0],
            old.ground_temperature,
            air.temp_air,
            air.pb,
            old.qsurf,
            air.qair,
        ),
    )
    x = compact_safe_c3.exchange(
        site.exchange,
        exchange.ExchangeInputs(
            swdown=air.swdown,
            qair=air.qair,
            qsurf=old.qsurf,
            t2m=air.temp_air,
            temp_growth=plant.temp_growth,
            pb=air.pb,
            u=a.u,
            v=a.v,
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
            q_cdrag=a.q_cdrag,
            rau=a.rau,
            tot_bare_soil=1.0 - plant.veget,
        ),
    )
    short = surface.surface_swnet(s, air.swdown[None])[0]
    e = energy.step(
        energy.EnergyInputs(
            temp_sol=old.ground_temperature,
            lwdown=air.lwdown,
            swnet=short,
            pb=air.pb,
            emis=s.emis[0],
            qair=air.qair,
            **energy.driver_air(air.temp_air, air.zlev, air.qair),
            soilflx=old.thermal.soilflx[0],
            rau=a.rau,
            u=a.u,
            v=a.v,
            q_cdrag=a.q_cdrag,
            vbeta=x.vbeta,
            vbeta_pft=x.vbeta_pft,
            valpha=x.valpha,
            vbeta1=x.vbeta1,
            vbeta2=x.vbeta2,
            vbeta3=x.vbeta3,
            vbeta3pot=x.vbeta3pot,
            vbeta4=x.vbeta4,
            vbeta4_pft=x.vbeta4_pft,
            vbeta5=x.vbeta5,
            soilcap=old.thermal.soilcap[0],
            veget_max=site.heat.veget_max[0, 1],
        )
    )
    return a, x, e


def proposal(site, column, flux, p, norm, row):
    """Feedback only sees actual changes up to the present source interval."""
    if p is None:
        return None
    y, context = row
    _, _, ground = water.interception(site.water, column, flux)
    ae = water.split_evaporation(column, flux.bare, 1 - flux.veget)
    raw = decoder.adjust(p, norm, column.soil, ground - ae, flux.transpir, flux.potential, y, context)
    return decoder.physical(raw, norm.channels)


def half_hour(site, plant, old, air, inundation, p, norm, row, *, trace=False):
    """DIFFUCO -> ENERBIL -> HYDROL -> CONDVEG -> THERMOSOIL."""
    if isinstance(site.water, water.StaticUSDA2):
        if p is not None:
            raise ValueError("static water control is restricted to the physical column")
    elif p is None:
        checkify.check(water.texture_matches(site.water, site.heat.njsc), "unsupported or mismatched USDA texture")
    else:
        checkify.check(jnp.all(site.heat.njsc == 2), "legacy water decoder requires USDA2")
    aero, x, e = exchange_step(site, plant, old, air, inundation)
    flux = water.WaterExchange(
        air.precip_rain, e.wet, e.bare, e.transpir, e.evapot, e.evapot_penm, plant.veget, plant.lai
    )
    column, w = water.step(
        site.water, old.soil, flux, proposal(site, old.soil, flux, p, norm, row), njsc=site.heat.njsc
    )

    def pft(v):
        return jnp.stack((jnp.zeros_like(v), v))[None]

    s = surface.compact_surface_step(
        pft(plant.veget),
        site.heat.veget_max,
        pft(plant.lai),
        pft(plant.height),
        air.zlev[None],
        air.temp_air[None],
        air.pb[None],
        aero.u[None],
        aero.v[None],
        site.surface,
        snowdz=site.snow["snowdz"],
    )
    t = heat.compact_heat_step(
        old.thermal,
        moisture(w.shumdiag_perma, w.mc_layh, w.mcl_layh, w.soilmoist),
        e.temp_sol[None],
        air.pb[None],
        site.heat,
        **site.snow,
    )
    new = Fast(column, t.next_state, s.next_state, e.temp_sol, e.qsurf, x.rstruct, w.humrel)
    checkify.check(
        w.feasible & (e.temp_sol > 273.15) & (e.snow == 0.0) & (e.flood == 0.0), "unsupported water/energy transition"
    )
    forcing = carbon.CompactCarbonForcing(x.gpp, air.temp_air, w.growth, t.next_state.stempdiag[0], w.shumdiag)
    ledger = Ledger(
        w.balance,
        w.canopy_balance,
        e.water_residual,
        e.energy_residual,
        (old.humrel > 1.0e-8) & (air.swdown > 1.0e-8),
        jnp.sum(column.soil.roots > 0.0),
        jnp.min(t.next_state.ptn),
        w.runoff,
        w.drain,
    )
    diagnostic = (aero, x, e, w, t, s, column, inundation) if trace else None
    return new, (forcing, ledger, diagnostic)


def advance(site, state, params, day, p=None, norm=None, *, trace=False):
    """Advance an entire day. Carry all memories across arbitrary chunk sizes."""
    checkify.check(state.clock + 48 == day.end_clock, "non-consecutive source clock")
    state = jax.lax.cond(day.new_year, lambda q: reset(site, q, day.air.pb[0]), lambda q: q, state)
    if p is None:
        rows = None
    else:
        dawn = decoder.Dawn(state.fast.soil.soil, state.fast.soil.limit)
        code = decoder.weather_code(p, norm, day.met[None])[0]
        rows = decoder.plan(p, norm, dawn, code)

    def step(fast, data):
        air, row = data
        return half_hour(site, state.plant, fast, air, state.inundation, p, norm, row, trace=trace)

    fast, (forcing, ledger, detail) = jax.lax.scan(step, state.fast, (day.air, rows))
    plant, c = carbon.carbon_step(state.plant, forcing, params, site.geometry)
    checkify.check(c.valid, "unsupported daily plant transition")
    checkify.check(jnp.abs(c.balance) < 1e-8, "live carbon balance")
    obs = jnp.stack((c.gpp, c.npp, c.agb, c.bgb, c.resp_maint, c.resp_growth))
    peaks = jax.tree.map(lambda x: jnp.max(jnp.abs(x)), ledger)
    summary = peaks._replace(
        heat_min=jnp.min(ledger.heat_min),
        water_available=jnp.sum(ledger.water_available),
        active_roots=ledger.active_roots[-1],
        runoff=jnp.sum(ledger.runoff),
        drainage=jnp.sum(ledger.drainage),
    )
    checkify.check(
        (summary.soil < 1e-8) & (summary.canopy < 1e-8) & (summary.evaporation < 1e-8) & (summary.energy < 1e-7),
        "water or energy imbalance",
    )
    daily = Daily(
        obs,
        c,
        summary,
        fast.soil.soil.roots,
        fast.soil.soil.mc,
        fast.thermal.ptn[0, :, 1],
        state.inundation,
        day.end_clock,
    )
    new = Column(fast, plant, state.inundation, day.end_clock)
    return new, (daily, detail) if trace else daily


def integrate(site, initial, params, days, p=None, norm=None, *, trace=False, remat=False):
    """Pure JAX. Apply checkify and check the error object before using a result."""
    if (p is None) != (norm is None):
        raise ValueError("weights and normalization must be supplied together")
    if params.shape != (4,) or days.met.shape[1:] != (48, 13):
        raise ValueError("expected four physical parameters and 48 intervals")

    def step(state, day):
        return advance(site, state, params, day, p, norm, trace=trace)

    return jax.lax.scan(jax.checkpoint(step) if remat else step, initial, days)
