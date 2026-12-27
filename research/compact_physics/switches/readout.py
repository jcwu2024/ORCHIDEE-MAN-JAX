"""Observe the signed m96_soil day without substituting any process.

Trace in a single isolated Python process. Scoped wrappers read original outputs
during JAX tracing, never mutate arrays or return changed values. Drop this module
entirely for the independent ordinary forward control.
"""

from unittest.mock import patch

import jax
import jax.numpy as jnp

from jax_orchidee.sechiba import diffuco as df
from research.monthly_coarse_graining import carbon_pilot as cp
from research.monthly_coarse_graining import compact_carbon as cc
from research.monthly_coarse_graining import large_model as model
from research.monthly_coarse_graining import negative_gpp


def budget(stock, gpp, parts, resource, pair):
    """Replay the actual carbon subroutine, including its pre-migration cohort values."""
    migrate = cp.migrate

    def branch(negative):
        seen = {}

        def report(age, frac):
            seen.update(age=age, frac=frac)
            return migrate(age, frac)

        with patch.object(cp, "migrate", report):
            if negative:
                new, b = negative_gpp.negative_day(stock, gpp, parts, resource, pair)
            else:
                new, b = cp.day(stock, jnp.concatenate((gpp[None], parts, resource[None])), pair)
        return new, b, seen["age"], seen["frac"]

    return jax.lax.cond(gpp < 0, lambda: branch(True), lambda: branch(False))


def carbon(old, new, site, params, day, row, pred, x):
    c = row.carbon
    end = pred.end
    f = cc.CompactCarbonForcing(x.gpp, day.air.temp_air, end.growth, end.stempdiag, end.shumdiag)
    *_, air, root, _ = cc.fold(f, params[1], site.geometry.root_weights)
    stock = old.plant.carbon
    parts = cc.maintenance_parts(stock[:12], air, root)
    raw, b, age, frac = budget(stock, c.gpp, parts, c.resource, params[2:])
    share = cp.fractions(stock[0], stock[12], c.resource, params[2])
    return dict(
        parts=parts,
        demand=parts.sum(),
        debit=b.draw,
        credit=b.credit,
        allocation=b.allocation,
        turnover=b.turnover,
        share=share,
        age=age,
        cohort=frac,
        shadow_error=jnp.max(jnp.abs(new.plant.carbon - raw)),
        uncut=c.maintenance_uncut,
        week=new.plant.moiavail_week,
        limit_w=c.limit_w,
        limit_n=c.limit_n,
        resource=c.resource,
        moisture=new.plant.soilhum_month @ site.geometry.nitrogen_weights,
        nitrogen_temp=new.plant.tsoil_month @ site.geometry.nitrogen_weights,
    )


def observe(site, old, params, day, p, norm):
    """Original signed advance. day has been encoded by large_model.encode."""
    layers = df.diffuco_c3_canopy_layer_integrals
    conductance = df.diffuco_vpd_boundary_conductance
    yin = df.diffuco_c3_assimilation_yin_layer
    hooks = {}

    def traced_yin(**kw):
        y = yin(**kw)
        hooks.update(valid_vc=y.valid_vc, valid_j=y.valid_j)
        return y

    def traced_layers(**kw):
        y = layers(**kw)
        hooks.update(
            calculate=y.calculate,
            limitation=y.info_limitphoto.astype(jnp.int8),
            fallback=y.fallback,
            vc_floor=kw["water_lim"] < 1.0 - kw["stress_vcmax"],
        )
        return y

    def traced_vpd(**kw):
        y = conductance(**kw)
        raw = kw["a1"][0] - kw["b1"][0] * y.vpd
        hooks.update(
            vpd_low=raw <= df.MIN_SECHIBA,
            vpd_high=raw >= 1.0 - df.MIN_SECHIBA,
            gs_floor=kw["water_lim"][:, 0] < 1.0 - kw["stress_gs"][0],
        )
        return y

    with (
        patch.object(df, "diffuco_c3_assimilation_yin_layer", traced_yin),
        patch.object(df, "diffuco_c3_canopy_layer_integrals", traced_layers),
        patch.object(df, "diffuco_vpd_boundary_conductance", traced_vpd),
    ):
        new, (row, pred, x) = model.advance(site, old, params, day, p, norm, signed=True, trace=True)
    for k in ("vc_floor", "vpd_low", "vpd_high", "gs_floor"):
        hooks[k] = hooks[k] & x.assimilate
    for k in ("valid_vc", "valid_j"):
        hooks[k] = hooks[k] & hooks["calculate"]
    report = dict(
        obs=row.obs,
        gpp=x.gpp,
        active=x.assimilate,
        roots=new.roots,
        h=pred.end.humrel,
        growth=pred.end.growth,
        wet=pred.wet,
        amount=pred.amount,
        gate=pred.logit,
        lai=old.plant.lai,
        vc=old.plant.vcmax,
        temp=old.plant.temp_growth,
        inundation=row.inundation,
        balance=row.carbon.balance,
        **hooks,
        **carbon(old, new, site, params, day, row, pred, x),
    )
    return new, report


def fixed(site, states, params, days, p, norm):
    """Each day is independently reset to its own archived midnight."""
    encoded = model.encode(p, norm, days)

    def step(pair):
        state, day = pair
        return observe(site, state, params, day, p, norm)[1]

    return jax.lax.map(step, (states, encoded))


def local(site, old, params, days, p, norm):
    """Only one restart at the window entrance. No teacher forcing."""
    return jax.lax.scan(
        lambda state, day: observe(site, state, params, day, p, norm), old, model.encode(p, norm, days)
    )[1]


def ordinary(site, old, params, days, p, norm):
    return model.hybrid_continue(site, old, params, days, p, norm, signed=True, trace=False, remat=False)[1].obs
