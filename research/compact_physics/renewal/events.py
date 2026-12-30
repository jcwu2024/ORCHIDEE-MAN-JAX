"""Output-only reductions. The state returned by phase_scan.advance is never replaced here."""

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np

from .. import phase_scan, transition

BITS = (
    "layer",
    "in_snow",
    "liquid_snow",
    "refreeze",
    "melt",
    "solid_input",
    "liquid_input",
    "actual_ice",
    "hydro_fraction",
    "thermal_fraction",
    "supply_in",
    "supply_out",
    "uptake",
    "positive_gpp",
    "no_ice_supply",
    "no_ice_new_layer",
    "under_mcr",
    "active",
    "bad_soil",
    "bad_canopy",
    "bad_evap",
    "bad_energy",
    "bad_snow",
    "bad_combined",
    "bad_state",
    "deep_ice",
    "below_zero",
    "root_cut",
    "snow_uptake",
)
BAD = tuple(k for k in BITS if k.startswith("bad_"))
TERMS = (
    "bottom_bin",
    "bottom_in",
    "bottom_a",
    "bottom_b",
    "bottom_after",
    "init_drain",
    "check_tr",
    "correction",
    "corrected",
    "drainage",
    "runoff",
    "ae",
    "ground",
    "transpir",
    "soil_balance",
    "canopy_balance",
    "energy_balance",
    "snow_balance",
    "combined_balance",
    "evap_balance",
)
SIDE = (
    # Independent outlet checks, including the historic warm-station heat
    # residual. Keep outside the 54 mother and 15 supervision fields.
    "temperature",
    "pcapa_en",
    "soilcap",
    "soilflx",
    "frozen",
    "exit_humrel",
    "exit_qsurf",
    "store_in",
    "previous_mc",
    "bare_charge",
    "rootsink",
    "transpot",
    "area",
    "beta",
    "beta_pot",
    "vevapp",
    "us_in",
    "roots_in",
    "us",
    "roots",
    "mc",
    "liquid",
    "throughfall",
    "ground",
    "ae",
    "store_out",
    "runoff",
    "drainage",
    "previous_snow",
    "snow_mass",
    "vevapsno",
    "subsinksoil",
    "melt",
    "snowdz",
    "snowliq",
    "snowgrain",
    "refreeze_by_layer",
    "snowheat",
    "snowtemp",
    "skin_energy",
    "skin_begin",
    "soilcap_in",
    "soilflx_in",
    "surfheat_incr",
    "coldcont_incr",
    "qair",
    "qsatt",
    "netrad",
    "latent_flux",
    "sensible",
    "snow_balance",
    "soil_balance",
    "canopy_balance",
    "energy_balance",
    "combined_balance",
    "potential_sub",
)


def flag(bits, name):
    return (np.asarray(bits, np.uint32) & (1 << BITS.index(name))) != 0


def summarize(site, day, d):
    """Strictly local total-water substitution at the stress *read*, never a new trajectory."""
    mc, liquid = d["mc"], d["liquid"]
    gap = mc - liquid
    ice = jnp.any(gap > 0, axis=1)
    mass = gap @ transition.water.weights(site.water.dz)
    h = d["exit_humrel"]
    available = h > 1e-8

    def no_ice(_):
        def read(total, roots, under):
            stress, _, _ = transition.diagnostics(site, total, total, roots, under)
            return stress.humrelv[0, 1], stress.nroot[0, 1], stress.us[0, 1]

        return jax.vmap(read)(mc, d["roots_in"], d["under_mcr"])

    alt, weights, us = jax.lax.cond(jnp.any(ice), no_ice, lambda _: (h, d["roots"], d["us"]), None)
    layer = jnp.any(d["snowdz"] > 0, axis=1)
    positive = d["transpir"] > 0
    residuals = (
        d["soil_balance"],
        d["canopy_balance"],
        d["evap_balance"],
        d["energy_balance"],
        d["snow_balance"],
        d["combined_balance"],
    )
    bad = tuple(~(jnp.abs(v) < t) for v, t in zip(residuals, (1e-8, 1e-8, 1e-8, 1e-7, 1e-8, 1e-8), strict=True))
    invalid = ~(
        jnp.all((mc >= liquid) & (liquid > 0) & jnp.isfinite(mc), axis=1)
        & jnp.isfinite(h)
        & jnp.isfinite(d["gpp"])
        & jnp.isfinite(d["temp_sol"])
        & (d["snow_mass"] >= 0)
        & jnp.all((d["snowliq"] >= 0) & (d["snowdz"] >= 0) & (d["snowtemp"] > 0), axis=1)
    )
    cond = (
        layer,
        d["previous_snow"] > 0,
        jnp.any(d["snowliq"] > 0, axis=1),
        jnp.any(d["refreeze_by_layer"] > 0, axis=1),
        d["melt"] > 0,
        day.precip_snow > 0,
        day.air.precip_rain > 0,
        ice,
        jnp.any(d["frozen"] > 0, axis=1),
        jnp.any(d["thermal_ice"] > 0, axis=1),
        d["humrel"] > 1e-8,
        available,
        positive,
        d["gpp"] > 0,
        ice & (alt > 1e-8),
        ice & jnp.any((weights > 0) & (d["roots"] == 0), axis=1),
        d["under_mcr"],
        d["active"],
        *bad,
        invalid,
        jnp.any(gap[:, 5:] > 0, axis=1),
        jnp.any(d["temperature"] <= 273.15, axis=1),
        jnp.any((d["roots_in"] > 0) & (d["roots"] == 0), axis=1),
        positive & (d["previous_snow"] > 0),
    )
    words = jnp.zeros(48, jnp.uint32)
    for i, (_, v) in enumerate(zip(BITS, cond, strict=True)):
        words = words | (v.astype(jnp.uint32) << jnp.uint32(i))
    index = jnp.argmax(jnp.any(jnp.stack((*bad, invalid)), axis=0))
    sample = {k: d[k][index] for k in TERMS}
    sample.update(
        step=index + 1,
        last_sink=d["rootsink"][index, -1],
        debit=d["rootsink"][index].sum(),
        implicit=(sample["bottom_a"] * sample["bottom_after"] + sample["bottom_b"]) / 48,
    )
    dh = jnp.where(ice, alt - h, 0.0)
    out = dict(
        bits=words,
        ice_peak=jnp.max(mass),
        ice_end=mass[-1],
        swe_peak=d["snow_mass"].max(),
        swe_end=d["snow_mass"][-1],
        melt=d["melt"].sum(),
        sub=d["vevapsno"].sum(),
        refreeze=d["refreeze_by_layer"].sum(),
        supply_end=h[-1],
        uptake=d["rootsink"].sum(),
        uptake_error=jnp.max(jnp.abs(d["rootsink"].sum(1) * d["area"] - d["transpir"])),
        h_min=jnp.min(dh),
        h_max=jnp.max(dh),
        us_gap=jnp.max(jnp.where(ice[:, None], jnp.abs(us - d["us"]), 0.0)),
        surface_min=d["temp_sol"].min(),
        water_peak=jnp.abs(d["combined_balance"]).max(),
        snow_error=jnp.abs(d["snow_balance"]).max(),
        air_min=day.air.temp_air.min(),
        supply_first=d["humrel"][0],
        supply_after=h[0],
        roots_first=(d["roots_in"][0] > 0).sum(),
        altmax=d["active_layer"].altmax[-1, 0, 1],
    )
    return out, sample


def step(site, params, state, day, *, mode, seed=None, water_audit=None):
    """Share the only physical implementation, including annual dispatch."""
    see = mode in ("events", "witness")
    end, (daily, _, edge, d, initial) = phase_scan.advance(
        site, state, params, day, seed=seed, observe=see, labels=mode == "witness", water_audit=water_audit
    )
    stats, water = summarize(site, day, d) if see else ({}, {})
    extra = {k: d[k] for k in SIDE} if mode == "witness" else {}
    if water_audit is not None:
        from ..source_water.contract import observations

        extra = observations(day, d)
    return end, (daily, edge, stats, water, extra, initial)


def solve(site, state, params, *tail, mode, water_audit=None):
    if len(tail) == 2:
        seed, day = tail
        return step(site, params, state, day, mode=mode, seed=seed, water_audit=water_audit)
    (days,) = tail
    fn = partial(step, site, params, mode=mode, water_audit=water_audit)
    if days.end_clock.shape[0] != 365:
        return jax.lax.scan(fn, state, days)

    # Preserve the single annual scan. The complete annual first-day exit is
    # a readout only, for comparison with the full JAX restart-year driver.
    def capture(previous, day):
        current, out = fn(previous, day)
        return current, (*out[:-1], current)

    end, history = jax.lax.scan(capture, state, days)
    return end, (*history[:-1], jax.tree.map(lambda a: a[0], history[-1]))
