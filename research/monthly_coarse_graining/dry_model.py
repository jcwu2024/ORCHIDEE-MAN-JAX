"""Daily hybrid with a half-hour scalar soil ledger and a dry-limit experiment.

The daily neural update and the original vector of C3 evaluations run once.
Within the day only surface, interception and scalar water carries are needed.
This is a research closure, not the multilayer HYDROL solver.
"""

from collections import namedtuple

import jax
import jax.numpy as jnp
from jax.experimental import checkify

from . import canopy_bridge as bridge
from . import compact_carbon as carbon
from . import daily_boundary as net
from . import daily_reduced as base
from . import dry_exchange, flux_boundary, flux_model, ledger_decoder, ledger_model, negative_gpp, scalar_under

Record = namedtuple(
    "Record",
    ledger_model.Record._fields
    + ("min_step_mm", "max_step_mm", "dry_steps", "blocked_steps", "negative_steps", "step_balance"),
)


def extend(p):
    return dict(p, release_time=jnp.zeros_like(p["stem"][1]))


def begin(site, p, column):
    return ledger_model.begin(site, p, column)


def encode(p, norm, days):
    return flux_model.encode(p, norm, days)


def settle(available, full, knots, prob, split, weight):
    """Blend the daily discharge with mandatory overflow for this time interval.

    For a nonnegative input either endpoint keeps between zero and capacity.
    For a negative input both return the whole deficit. The outlet split
    applies to the learned discharge; excess above capacity leaves as runoff.
    """
    overflow = jax.nn.relu(available - full)
    learned = prob @ jax.nn.relu(available - knots)
    runoff = weight * learned * split + (1.0 - weight) * overflow
    drainage = weight * (learned - learned * split)
    return runoff, drainage


def discharge(site, p, memory, previous, rows):
    """Rates use the available forcing, daily memory and *previous* day flows."""
    full = ledger_decoder.capacity(site)
    # Previous signed ground, bare (energy term), transpiration, interception.
    v = previous[jnp.array([3, 2, 0, 1])]
    scores = net.dense(p["release"], jnp.concatenate((memory, jnp.arcsinh(v))))
    knots = jnp.linspace(0.0, 1.0, ledger_decoder.KNOTS) * full
    prob = jax.nn.softmax(scores[:-1])
    split = jax.nn.sigmoid(scores[-1])
    timing = jax.nn.softmax(rows @ p["release_time"])

    def apply(i, amount):
        runoff, drain = settle(amount, full, knots, prob, split, timing[i])
        # Use the pre-smoothing volume criterion. No source profile is available here.
        under = scalar_under.flag(amount - runoff - drain, site.water.dz)
        return runoff, drain, under

    return apply


def restrict_ends(y, closed):
    """Apply current HYDROL exits, with no shift on STOMATE soil forcing."""
    e = y.prediction.end
    # In this one mineral tile MCW=MCR. In the under-residual state all
    # redistributed nodes are at or below MCW. Hence the clipped growth
    # factor in hydrol.f90 6674-6685 also vanishes, without assuming that
    # the under branch itself directly writes vegstressv.
    end = e._replace(
        humrel=jnp.where(closed, 0.0, e.humrel),
        growth=jnp.where(closed, 0.0, e.growth),
        shumdiag=jnp.where(closed[:, None], 0.0, e.shumdiag),
    )
    return y._replace(prediction=y.prediction._replace(end=end), limit=jnp.where(closed, 0.0, y.limit))


def advance(site, old, params, day, p, norm, *, restrict=True, training=False, trace=False):
    state = base.opening(site, old.canopy, day)
    full = ledger_decoder.capacity(site)
    q = ledger_decoder.condition(p, old.soil_mm, full)
    features = net.dawn(site, state.plant, state.inundation, day.new_year)
    memory, y = flux_boundary.decode(q, norm, state.memory, features, state.previous, day)
    end = y.prediction.end
    checkify.check(
        jnp.all(jnp.isfinite(memory))
        & jnp.all(jnp.isfinite(end.qsurf))
        & jnp.all(end.qsurf >= 0.0)
        & jnp.all(jnp.isfinite(end.humrel))
        & jnp.all(jnp.isfinite(y.temperature))
        & jnp.all(y.temperature > 273.15)
        & jnp.all(jnp.isfinite(y.limit)),
        "invalid warm surface at {clock}",
        clock=day.end_clock,
    )
    fields = net.inlet(end, state.humrel, state.qsurf)
    air = day.air
    x = bridge.evaluate(site, state.plant, air, state.inundation, fields.humrel, fields.qsurf)
    aero = bridge.recover_aero_energy(
        site, state.plant, air, fields.qsurf, state.surface, state.temperature, y.temperature
    )
    z = dry_exchange.exchange(
        site,
        state.plant,
        air,
        fields.humrel,
        x,
        state.store,
        state.rstruct,
        bridge.entering(state.temperature, y.temperature),
        aero.speed_drag,
        bridge.entering(state.limit, y.limit),
        aero.energy_exchange,
        old.ae,
        old.soil_mm,
        discharge(site, q, memory, state.previous, day.code.rows),
        restrict=restrict,
    )
    f = z.flux
    y = restrict_ends(y, z.under & restrict)
    end = y.prediction.end
    balance = jnp.max(jnp.abs(f.balance))
    checkify.check(
        (balance < 1e-8)
        & jnp.all(f.vbeta1 == 0.0)
        & jnp.all(jnp.isfinite(f.transpir + f.bare + f.wet))
        & jnp.all(jnp.isfinite(z.rstruct))
        & jnp.all(jnp.where(z.humrel > 1e-8, True, f.transpir == 0.0))
        & jnp.all(z.humrel == bridge.entering(state.humrel, end.humrel)),
        "invalid canopy or source step at {clock}",
        clock=day.end_clock,
    )
    gpp = jnp.where(z.active, x.gpp, 0.0)
    gs = jnp.where(z.active, x.gsmean, 0.0)
    forcing = carbon.CompactCarbonForcing(gpp, air.temp_air, end.growth, end.stempdiag, end.shumdiag)
    plant, c = negative_gpp.carbon_step(state.plant, forcing, params, site.geometry)
    checkify.check(c.valid & (jnp.abs(c.balance) < 1e-8), "invalid live carbon at {clock}", clock=day.end_clock)
    obs = jnp.stack((c.gpp, c.npp, c.agb, c.bgb, c.resp_maint, c.resp_growth))
    previous = jnp.stack((f.transpir.sum(), f.wet.sum(), f.bare.sum(), f.ground.sum()))
    canopy = flux_model.State(
        plant,
        memory,
        end.humrel[-1],
        end.qsurf[-1],
        state.inundation,
        day.end_clock,
        aero.final_surface,
        y.temperature[-1],
        f.store[-1],
        z.rstruct[-1],
        y.limit[-1],
        previous,
    )
    state_out = ledger_model.State(canopy, z.soil_mm[-1], z.ae[-1])
    ae, tr, runoff, drain = (v.sum() for v in (z.ae, z.uptake, z.runoff, z.drainage))
    rain = air.precip_rain.sum()
    gap = (z.soil_mm - bridge.entering(old.soil_mm, z.soil_mm)) - f.ground + z.ae + z.uptake + z.runoff + z.drainage
    step_balance = jnp.max(jnp.abs(gap))
    residual = (
        (state_out.soil_mm - old.soil_mm) + (canopy.store - state.store) + previous[1] + ae + tr + runoff + drain - rain
    )
    low, high = z.soil_mm.min(), z.soil_mm.max()
    checkify.check(
        (jnp.abs(residual) < 1e-8)
        & (step_balance < 1e-8)
        & jnp.all(z.runoff >= 0.0)
        & jnp.all(z.drainage >= 0.0)
        & (high <= full + 1e-8)
        & jnp.isfinite(z.ae[-1]),
        "invalid soil water at {clock}",
        clock=day.end_clock,
    )
    if not training:
        checkify.check(low >= 0.0, "soil water deficit during day ending {clock}: {mm} mm", clock=day.end_clock, mm=low)
    rec = Record(
        obs,
        c,
        state.inundation,
        day.end_clock,
        z.active.sum(),
        ((z.humrel > 1e-8) & (air.swdown > 1e-8)).sum(),
        z.humrel.mean(),
        gs.sum(),
        fields.qsurf.min(),
        end.stempdiag.min(),
        rain,
        *previous,
        canopy.store,
        balance,
        y.temperature.min(),
        state_out.soil_mm,
        ae,
        tr,
        runoff,
        drain,
        residual,
        low,
        high,
        z.under.sum(),
        (x.assimilate & ~z.active).sum(),
        (z.soil_mm < 0.0).sum(),
        step_balance,
    )
    return state_out, (rec, y, f) if trace else rec


def _scan(site, initial, params, encoded, p, norm, *, restrict, training, trace, remat):
    dz = site.water.dz
    if dz.shape != (11,) or params.shape != (4,) or encoded.end_clock.ndim != 1 or not encoded.end_clock.size:
        raise ValueError("expected an 11-node soil, four parameters and consecutive days")
    checkify.check(
        jnp.all(site.heat.njsc == 2)
        & (dz[0] == 0.0)
        & jnp.all(dz[1:] > 0.0)
        & (jnp.abs(dz.sum() - 2000.0) < 1e-5)
        & (initial.soil_mm >= 0.0)
        & (initial.soil_mm <= ledger_decoder.capacity(site) + 1e-8),
        "requires the warm 2 m USDA2 mineral column and valid restart",
    )

    def step(s, d):
        return advance(site, s, params, d, p, norm, restrict=restrict, training=training, trace=trace)

    return jax.lax.scan(jax.checkpoint(step) if remat else step, initial, encoded)


def scan(site, initial, params, encoded, p, norm, *, restrict=True, trace=False, remat=False):
    return _scan(site, initial, params, encoded, p, norm, restrict=restrict, training=False, trace=trace, remat=remat)


def integrate(site, column, params, days, p, norm, *, restrict=True, trace=False, remat=False):
    return scan(
        site,
        begin(site, p, column),
        params,
        encode(p, norm, days),
        p,
        norm,
        restrict=restrict,
        trace=trace,
        remat=remat,
    )


def loss_trace(site, column, params, days, p, norm, *, restrict):
    """Training diagnostics keep all infeasible steps. They never certify a trajectory."""
    return _scan(
        site,
        begin(site, p, column),
        params,
        encode(p, norm, days),
        p,
        norm,
        restrict=restrict,
        training=True,
        trace=True,
        remat=True,
    )[1]
