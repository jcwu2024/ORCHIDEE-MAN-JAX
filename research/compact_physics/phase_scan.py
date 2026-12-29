"""Physical Compact scan with the source phase transition, no decoder or snow model.

The complete JAX and legacy Compact implementations are unchanged. Carry
the liquid profile through the annual thermal initialization. HYDROL derives
its next entering ice from the new temperature and total liquid + ice.
"""

import jax
import jax.numpy as jnp
from jax.experimental import checkify

from research.monthly_coarse_graining import bridge_cold_model as cold
from research.monthly_coarse_graining import bridge_origin_labels as origin
from research.monthly_coarse_graining import compact_model as model
from research.monthly_coarse_graining import compact_prepare as cp
from research.monthly_coarse_graining import negative_gpp

from . import activity
from . import transition as tr


def interval(site, plant, inundation, carry, air, *, observe):
    fast, liquid = carry
    aero, x, e = model.exchange_step(site, plant, fast, air, inundation)
    tr.check_surface(air.temp_air, site.snow["snowdz"], e.snow, e.flood, e.temp_sol)
    flux = cp.w.WaterExchange(
        air.precip_rain, e.wet, e.bare, e.transpir, e.evapot, e.evapot_penm, plant.veget, plant.lai
    )
    soil, liq, ice, h, stress, shum, moist, budget, entry, temp = tr.solve(site, fast, liquid, flux)

    def pft(v):
        return jnp.stack((jnp.zeros_like(v), v))[None]

    s = cp.s.compact_surface_step(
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
    thermo, props = tr.heat(site, fast.thermal, moist, e.temp_sol, air.pb)
    new = cp.Fast(soil, thermo, s.next_state, e.temp_sol, e.qsurf, x.rstruct, h)
    forcing = cp.c.CompactCarbonForcing(x.gpp, air.temp_air, stress, thermo.stempdiag[0], shum)
    bal, canopy, runoff, drain = budget
    ledger = model.Ledger(
        bal,
        canopy,
        e.water_residual,
        e.energy_residual,
        (fast.humrel > 1e-8) & (air.swdown > 1e-8),
        jnp.sum(soil.soil.roots > 0),
        jnp.min(thermo.ptn),
        runoff,
        drain,
    )
    stats = dict(
        thermal=jnp.max(props.profil_froz),
        hydro=jnp.max(ice),
        latent=jnp.max(props.pcappa_supp),
        surface=e.temp_sol,
        entry=jnp.max(entry),
        liquid_gap=jnp.max(soil.soil.mc - liq),
    )
    detail = None
    if observe:
        detail = dict(
            temperature=thermo.ptn[0, :, 1],
            bare_temperature=thermo.ptn[0, :, 0],
            frozen=ice,
            entering=entry,
            liquid=liq,
            mc=soil.soil.mc,
            temp_hydro=temp,
            thermal_ice=props.profil_froz[0, :, 1],
            pcapa_en=thermo.pcapa_en[0, :, 1],
            supp=props.pcappa_supp[0, :, 1],
            pkappa=props.pkappa[0, :, 1],
            soilflx=thermo.soilflx[0],
            soilcap=thermo.soilcap[0],
            surface=e.temp_sol,
            snow=e.snow,
            flood=e.flood,
            humrel=fast.humrel,
            qsurf=fast.qsurf,
            growth=stress,
            shumdiag=shum,
            stempdiag=thermo.stempdiag[0],
            gpp=x.gpp,
            gsmean=x.gsmean,
            wet=e.wet,
            transpir=e.transpir,
            bare=e.bare,
            temp_sol=e.temp_sol,
            active=x.assimilate,
            roots=soil.soil.roots,
            us=soil.soil.us,
        )
    return (new, liq), (forcing, ledger, ice, stats, detail)


def advance(site, state, params, day, *, seed=None, observe=False, labels=False):
    """One daily STOMATE step after the 48 physical half-hours."""
    first = seed is not None
    tracked = isinstance(state, activity.State)
    if tracked != isinstance(day, activity.Days):
        raise ValueError("active-layer carry and source calendar must travel together")
    if tracked:
        checkify.check(jnp.all(day.precip_snow == 0), "unsupported snowfall")
        checkify.check(jnp.all((day.dayno >= 1) & (day.dayno <= 361)), "invalid soilcarbon source day")
    if first:
        cold.check_origin(state.column, day)
        air = cold.first_wind(day.air)
    else:
        checkify.check(state.clock + 48 == day.end_clock, "non-consecutive source clock")
        checkify.check(day.new_year == (state.clock % 17520 == 0), "annual reset clock")
        annual = activity.annual if tracked else tr.annual
        state = jax.lax.cond(day.new_year, lambda q: annual(site, q, day.air.pb[0]), lambda q: q, state)
        air = day.air
    col = state.column
    checkify.check(cp.w.texture_matches(site.water, site.heat.njsc), "mismatched soil texture")
    checkify.check(
        jnp.all(jnp.isfinite(state.liquid) & (state.liquid > 0) & (state.liquid <= col.fast.soil.soil.mc))
        & jnp.all((state.frozen >= 0) & (state.frozen <= 1)),
        "invalid inlet water or ice",
    )
    checkify.check(
        jnp.all(col.fast.surface.frac_snow_veg == 0) & jnp.all(col.fast.surface.frac_snow_nobio == 0),
        "unsupported snow cover",
    )

    def step(carry, row):
        pair, active = carry
        atmosphere, dayno = row
        nxt, outputs = interval(site, col.plant, col.inundation, pair, atmosphere, observe=observe or labels)
        if tracked:
            active = activity.update(site, nxt[0].thermal.ptn, active, dayno)
            if observe:
                previous = pair[0]
                outputs[-1].update(
                    active_layer=active,
                    dayno=dayno,
                    previous_mc=previous.soil.soil.mc,
                    previous_liquid=pair[1],
                    roots_in=previous.soil.soil.roots,
                    us_in=previous.soil.soil.us,
                    wet_long=nxt[0].thermal.shum_ngrnd_permalong,
                    wet_in=previous.thermal.shum_ngrnd_permalong,
                    previous_ptn=previous.thermal.ptn,
                    exit_humrel=nxt[0].humrel,
                    exit_qsurf=nxt[0].qsurf,
                    soil_balance=outputs[1].soil,
                    energy_balance=outputs[1].energy,
                    evap_balance=outputs[1].evaporation,
                    canopy_balance=outputs[1].canopy,
                    store_in=previous.soil.store,
                    store_out=nxt[0].soil.store,
                    ae=nxt[0].soil.ae,
                    runoff=outputs[1].runoff,
                    drainage=outputs[1].drainage,
                    rootsink=cp.w.uptake(previous.soil.soil.us, outputs[-1]["transpir"]),
                )
        return (nxt, active), (*outputs, nxt if first else None)

    carry = ((col.fast, state.liquid), state.active if tracked else None)
    rows = (air, day.dayno if tracked else None)
    ((fast, liq), active), (forcing, ledger, ice, stats, detail, history) = jax.lax.scan(step, carry, rows)
    if first:
        checkify.check(jnp.all(forcing.gpp == 0), "cold GPP before establishment")
        plant, c, obs = cold.establish(col.plant, seed, forcing, params, site.geometry)
        initial = tuple(jax.tree.map(lambda v: v[0], history)) + (ice[0],)
    else:
        # npp_calc 383–386, 499–530. Share Hybrid's signed reserve accounting.
        # Nonnegative days use the original carbon step, including the occupied-stock domain.
        plant, c = negative_gpp.carbon_step(col.plant, forcing, params, site.geometry)
        checkify.check(c.valid & (jnp.abs(c.balance) < 1e-8), "invalid carbon transition")
        obs = jnp.stack((c.gpp, c.npp, c.agb, c.bgb, c.resp_maint, c.resp_growth))
        initial = None
    peaks = jax.tree.map(lambda v: jnp.max(jnp.abs(v)), ledger)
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
    daily = model.Daily(
        obs,
        c,
        summary,
        fast.soil.soil.roots,
        fast.soil.soil.mc,
        fast.thermal.ptn[0, :, 1],
        col.inundation,
        day.end_clock,
    )
    end = state._replace(column=cp.Column(fast, plant, col.inundation, day.end_clock), liquid=liq, frozen=ice[-1])
    if tracked:
        end = end._replace(active=active)
    extrema = {k: jnp.max(v) for k, v in stats.items()}
    extrema.update(
        min_surface=jnp.min(stats["surface"]),
        thermal_steps=jnp.sum(ledger.heat_min <= tr.th.ZERO_CELSIUS + tr.th.FR_DT / 2),
        hydro_steps=jnp.sum(stats["hydro"] > 0),
        surface_steps=jnp.sum(stats["surface"] <= tr.th.ZERO_CELSIUS),
    )
    boundary = dict(
        veget=col.plant.veget,
        store=fast.soil.store,
        us=fast.soil.soil.us,
        next_humrel=fast.humrel,
        next_qsurf=fast.qsurf,
        carbon=plant.carbon,
        liquid=liq,
        frozen=ice[-1],
    )
    if labels:
        boundary.update({k: detail[k] for k in (*origin.HALF_HOUR, *origin.PROFILES)})
        boundary.update(lai=col.plant.lai, vcmax=col.plant.vcmax, temp_growth=col.plant.temp_growth)
    return end, (daily, extrema, boundary, detail if observe else None, initial)


def first(site, state, params, seed, day, *, labels=False):
    return advance(site, state, params, day, seed=seed, labels=labels)


def integrate(site, state, params, days, *, observe=False, labels=False):
    """No implicit reset or re-entry after failure. Compile with compact_run.compile_checked."""
    if params.shape != (4,) or days.met.shape[1:] != (48, 13) or days.end_clock.shape[0] == 0:
        raise ValueError("invalid parameter, day or meteorology schema")
    return jax.lax.scan(lambda s, d: advance(site, s, params, d, observe=observe, labels=labels), state, days)
