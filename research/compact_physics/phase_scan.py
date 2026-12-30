"""Physical Compact scan with source phase transition and explicit snow.

The complete JAX and legacy Compact implementations are unchanged. Carry
the liquid profile through the annual thermal initialization. HYDROL derives
its next entering ice from the new temperature and total liquid + ice.
"""

from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax.experimental import checkify

from research.monthly_coarse_graining import bridge_cold_model as cold
from research.monthly_coarse_graining import bridge_origin_labels as origin
from research.monthly_coarse_graining import compact_model as model
from research.monthly_coarse_graining import compact_prepare as cp
from research.monthly_coarse_graining import negative_gpp

from . import activity, decline, snow
from . import transition as tr
from .source_water import contract


def interval(site, plant, inundation, carry, air, *, observe, snowfall=None, water_audit=None):
    fast, liquid = carry[:2]
    tracked = len(carry) == 3
    if tracked != (snowfall is not None):
        raise ValueError("snow forcing without its state or vice versa")
    if water_audit is not None and not (tracked and observe and type(water_audit) is contract.PaperWater):
        raise ValueError("paper water needs the tracked observed column")
    aero, x, e = model.exchange_step(site, plant, fast, air, inundation)
    if tracked:
        # Drop the unused preliminary energy result. In a compiled scan the
        # only live ENERBIL call uses DIFFUCO's snow beta.
        previous = carry[2]
        x, e, heat = snow.exchange(site, fast, air, aero, x, previous)
        pack, step, balance = snow.evolve(fast, air, aero, e, heat, previous, snowfall, water_audit=water_audit)
    else:
        tr.check_surface(air.temp_air, site.snow["snowdz"], e.snow, e.flood, e.temp_sol)
    flux = cp.w.WaterExchange(
        air.precip_rain, e.wet, e.bare, e.transpir, e.evapot, e.evapot_penm, plant.veget, plant.lai
    )
    taken = {}
    options = dict(snow_step=step, ae_ns=previous.ae_ns) if tracked else {}
    soil, liq, ice, h, stress, shum, moist, budget, entry, temp = tr.solve(
        site, fast, liquid, flux, observe=taken, water_audit=water_audit, **options
    )

    def pft(v):
        return jnp.stack((jnp.zeros_like(v), v))[None]

    if tracked:
        # hydrol_diag_soil: next split reads AE times frac_bare_ns. The
        # instantaneous column debit and its water ledger use unscaled AE.
        pack = pack._replace(ae_ns=(soil.ae * (1.0 - plant.veget))[None])
        s = snow.surface(site, plant, air, aero, pack)
        checkify.check(snow.consistent(pack, s), "invalid explicit snow or cover")
        thermo, props = tr.heat(
            site, fast.thermal, moist, e.temp_sol, air.pb, pack=pack, cover=s, observe=taken if observe else None
        )
        # veget_max is checked to be exactly [0,1] inside heat.
        pack = pack._replace(gtemp=thermo.ptn[:, 0, 1])
        skin = snow.skin(e.temp_sol, pack)
    else:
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
        ).next_state
        thermo, props = tr.heat(site, fast.thermal, moist, e.temp_sol, air.pb)
        skin = e.temp_sol
    new = cp.Fast(soil, thermo, s, skin, e.qsurf, x.rstruct, h)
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
        surface=skin,
        entry=jnp.max(entry),
        liquid_gap=jnp.max(soil.soil.mc - liq),
    )
    if tracked:
        combined = bal + canopy + balance
        checkify.check(contract.residual(combined, water_audit), "combined snow canopy soil water")
        stats.update(snow_balance=jnp.abs(balance), total_balance=jnp.abs(combined), snow_depth=jnp.sum(pack.snowdz))
    detail = None
    if observe:
        detail = dict(
            **taken,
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
            surface=skin,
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
            temp_sol=skin,
            active=x.assimilate,
            roots=soil.soil.roots,
            us=soil.soil.us,
        )
        if tracked:
            detail.update(
                transpot=e.transpot,
                beta=x.vbeta3,
                beta_pot=x.vbeta3pot,
                vevapp=e.vevapp,
                skin_in=fast.ground_temperature,
                skin_begin=fast.thermal.temp_sol_beg[0],
                skin_energy=e.temp_sol,
                qair=air.qair,
                qsatt=x.qsatt_surface,
                previous_snow=previous.snow[0],
                previous_snowdz=previous.snowdz[0],
                snow_mass=pack.snow[0],
                potential_sub=e.snow,
                snowdz=pack.snowdz[0],
                density=pack.snowrho[0],
                snowliq=pack.snowliq[0],
                snowtemp=pack.snowtemp[0],
                snowheat=pack.snowheat[0],
                snowgrain=pack.snowgrain[0],
                age=pack.snow_age[0],
                melt=step.snow_state.tot_melt[0],
                melt_by_layer=step.melt_mass_by_layer[0],
                refreeze_by_layer=step.refreeze_mass_by_layer[0],
                percolation=step.liquid_percolation_by_interface[0],
                excess=step.liquid_excess_energy[0],
                melt_heat=step.melt_refreeze_energy[0],
                maxmass=step.snowmelt_from_maxmass[0],
                vbeta1=x.vbeta1,
                vevapsno=step.vevapsno[0],
                subsinksoil=step.subsinksoil[0],
                ae_next=pack.ae_ns[0],
                gtemp_in=previous.gtemp[0],
                gtemp=pack.gtemp[0],
                snow_balance=balance,
                combined_balance=combined,
                grndflux=pack.grndflux[0],
                phpsnow=heat.phpsnow[0],
                pgflux=heat.pgflux[0],
                temp_sol_add=heat.temp_sol_add[0],
                temp_sol_add_exit=pack.temp_sol_add[0],
                netrad=e.netrad,
                latent_flux=e.fluxlat,
                sensible=e.fluxsens,
                soilcap_in=fast.thermal.soilcap[0],
                soilflx_in=fast.thermal.soilflx[0],
                albedo_in=fast.surface.albedo[0],
                albedo=s.albedo[0],
                cover=s.frac_snow_veg[0],
                cover_in=fast.surface.frac_snow_veg[0],
                z0m=s.z0m[0],
                z0m_in=fast.surface.z0m[0],
                swnet=cp.s.surface_swnet(fast.surface, air.swdown[None])[0],
                swdown=air.swdown,
            )
    nxt = (new, liq, pack) if tracked else (new, liq)
    return nxt, (forcing, ledger, ice, stats, detail)


class Prefix(NamedTuple):
    """The same day's actual pre-midnight contributions. Never inferred from a daily average."""

    forcing: object
    ledger: object
    ice: object
    stats: object


def advance(
    site,
    state,
    params,
    day,
    *,
    seed=None,
    observe=False,
    labels=False,
    snapshots=False,
    water_audit=None,
    stop=None,
    prefix=None,
):
    """One daily STOMATE step after the 48 physical half-hours."""
    first = seed is not None
    tracked = isinstance(state, activity.State)
    if stop is not None or prefix is not None:
        if first or not tracked or water_audit is not None or labels or snapshots:
            raise ValueError("intraday restarts require an established strict source day")
        if stop is not None and (prefix is not None or type(stop) is not int or not 0 < stop < 48):
            raise ValueError("cut must precede the daily update")
        if prefix is not None and (not isinstance(prefix, Prefix) or not 0 < prefix.forcing.gpp.shape[0] < 48):
            raise ValueError("missing pre-cut forcing")
    if water_audit is not None and not (tracked and observe and not labels):
        raise ValueError("source water comparison is observed research only")
    if tracked != isinstance(day, activity.Days):
        raise ValueError("active-layer carry and source calendar must travel together")
    if tracked:
        checkify.check(snow.consistent(state.pack, state.column.fast.surface), "inconsistent snow checkpoint")
        checkify.check(jnp.all((day.dayno >= 1) & (day.dayno <= 361)), "invalid soilcarbon source day")
    if first:
        cold.check_origin(state.column, day)
        air = cold.first_wind(day.air)
    elif prefix is not None:
        # Annual actions happened before the very first interval of this day.
        count = prefix.forcing.gpp.shape[0]
        if any(a.shape[0] != count for a in jax.tree.leaves(prefix)):
            raise ValueError("inconsistent prefix length")
        checkify.check(state.clock + (48 - count) == day.end_clock, "wrong partial source day")
        checkify.check(day.new_year == ((state.clock - count) % 17520 == 0), "partial annual clock")
        checkify.check(contract.finite(prefix) & jnp.all(state.frozen == prefix.ice[-1]), "invalid prefix")
        air = day.air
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
    if not tracked:
        checkify.check(
            jnp.all(col.fast.surface.frac_snow_veg == 0) & jnp.all(col.fast.surface.frac_snow_nobio == 0),
            "unsupported snow cover",
        )

    def step(carry, row):
        pair, active = carry
        atmosphere, dayno, snowfall = row
        opts = dict(snowfall=snowfall) if tracked else {}
        if water_audit is not None:
            opts["water_audit"] = water_audit
        nxt, outputs = interval(site, col.plant, col.inundation, pair, atmosphere, observe=observe or labels, **opts)
        if tracked:
            if water_audit is not None:
                outputs[-1]["before"] = dict(
                    fast=pair[0],
                    liquid=pair[1],
                    pack=pair[2],
                    active=active,
                    plant=col.plant,
                    inundation=col.inundation,
                    air=atmosphere,
                    snow=snowfall,
                    dayno=dayno,
                )
                checkify.check(contract.finite((nxt, outputs[:3])), "nonfinite water audit state")
            active = activity.update(site, nxt[0].thermal.ptn, active, dayno)
            if observe:
                previous = pair[0]
                if snapshots:
                    outputs[-1]["snapshot"] = dict(
                        fast=nxt[0], pack=nxt[2], plant=col.plant, inundation=col.inundation, forcing=outputs[0]
                    )
                outputs[-1].update(
                    vegetation=col.plant.veget,
                    lai=col.plant.lai,
                    temp_growth=col.plant.temp_growth,
                    inundation=col.inundation,
                    vcmax=col.plant.vcmax,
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
                )
        return (nxt, active), (*outputs, nxt if first else None)

    pair = (col.fast, state.liquid, state.pack) if tracked else (col.fast, state.liquid)
    carry = (pair, state.active if tracked else None)
    rows = (air, day.dayno if tracked else None, day.precip_snow if tracked else None)
    if stop is not None:
        rows = jax.tree.map(lambda v: v[:stop], rows)
    elif prefix is not None:
        rows = jax.tree.map(lambda v: v[count:], rows)
    (pair, active), (forcing, ledger, ice, stats, detail, history) = jax.lax.scan(step, carry, rows)
    fast, liq = pair[:2]
    if stop is not None:
        cut = activity.State(
            cp.Column(fast, col.plant, col.inundation, day.end_clock - (48 - stop)), liq, ice[-1], active, pair[2]
        )
        prior = Prefix(forcing, ledger, ice, stats)
        checkify.check(contract.finite((cut, prior)), "nonfinite partial day")
        checkify.check(
            (jnp.max(jnp.abs(ledger.soil)) < 1e-8)
            & (jnp.max(jnp.abs(ledger.canopy)) < 1e-8)
            & (jnp.max(jnp.abs(ledger.evaporation)) < 1e-8)
            & (jnp.max(jnp.abs(ledger.energy)) < 1e-7),
            "partial closure",
        )
        return cut, (prior, detail)
    if prefix is not None:
        # STOMATE and budgets see all 48 actual samples once, in original order.
        forcing, ledger, ice, stats = jax.tree.map(
            lambda a, b: jnp.concatenate((a, b)), prefix, Prefix(forcing, ledger, ice, stats)
        )
        # XLA may turn sum(concat(left, right)) into two partial sums.
        # Preserve the uninterrupted 48-interval reduction for both water
        # totals. This barrier is an identity and only used after a cut.
        ledger = ledger._replace(
            runoff=jax.lax.optimization_barrier(ledger.runoff),
            drainage=jax.lax.optimization_barrier(ledger.drainage),
        )
    if first:
        checkify.check(jnp.all(forcing.gpp == 0), "cold GPP before establishment")
        plant, c, obs = cold.establish(col.plant, seed, forcing, params, site.geometry)
        initial = tuple(jax.tree.map(lambda v: v[0], history[:2])) + (ice[0],)
    else:
        # Prescribed PFT14 remains occupied after C3 deactivation. A legacy
        # three-field Phase is only replayed with its historical domain.
        update = decline.carbon_step if tracked else negative_gpp.carbon_step
        plant, c = update(col.plant, forcing, params, site.geometry)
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
        contract.residual(summary.soil, water_audit)
        & (summary.canopy < 1e-8)
        & (summary.evaporation < 1e-8)
        & (summary.energy < 1e-7),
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
        end = end._replace(active=active, pack=pair[2])
    if water_audit is not None:
        checkify.check(contract.finite(end), "nonfinite water audit midnight")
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


def integrate(site, state, params, days, *, observe=False, labels=False, snapshots=False):
    """No implicit reset or re-entry after failure. Compile with compact_run.compile_checked."""
    if params.shape != (4,) or days.met.shape[1:] != (48, 13) or days.end_clock.shape[0] == 0:
        raise ValueError("invalid parameter, day or meteorology schema")
    return jax.lax.scan(
        lambda s, d: advance(site, s, params, d, observe=observe, labels=labels, snapshots=snapshots), state, days
    )
