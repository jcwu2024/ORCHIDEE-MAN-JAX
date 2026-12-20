"""Two isolated neural substitutions in the checked rooted daily hybrid.

Physics is called through the same functions as rooted_model and signed_rooted.
The control runs this adapter as well, so differences caused by the wrapper can
be detected independently of changes in weather encoding or memory retention.
"""

import jax
import jax.numpy as jnp
from jax.experimental import checkify

from . import architecture_network as network
from . import compact_carbon, daily_canopy, negative_gpp, projection_fit, rooted_model
from . import daily_boundary as net
from . import daily_reduced as base
from . import rooted_boundary as decoder


def decode(p, norm, memory, entering, prior_h, plant, code, qair, *, variant):
    """Mirror rooted_boundary.decode, changing only the dispatch of the GRU gates."""
    features = jnp.concatenate((plant, entering, (entering != 0.0).astype(plant.dtype), prior_h[None]))
    new = network.remember(p, memory, features, code.summary, variant=variant)
    offset = net.dense(p["decoder"], jnp.concatenate((memory, new, features)))
    x = jnp.tanh(code.rows + offset[None, :])
    x = x + jnp.tanh(net.dense(p["refine"], x))
    y = net.dense(p["out"], x)
    wet = y[:, :11]
    amount = jax.nn.sigmoid(y[:, 11:22])
    roots, h, g, gate, profile = decoder.uptake(entering, wet, amount)
    q = qair + norm.humidity.inverse(y[:, 22])
    q = 0.001 * jax.nn.softplus(q / 0.001)
    end = net.Fields(h, q, g, norm.temperature.inverse(y[:, 23:]), profile)
    moisture = jax.nn.sigmoid(net.dense(p["aux"], new))
    return new, decoder.Prediction(end, gate, wet, amount, moisture, roots)


def prescribed(p, norm, sample, reset_roots, initial_h, year, *, variant):
    """As in rooted_boundary.prescribed. Only the pretraining canopy is given."""
    codes = network.encode(p, norm, sample.weather, variant=variant)
    initial = (jnp.tanh(net.dense(p["initial"], sample.initial)), reset_roots, initial_h)

    def day(state, rows):
        memory, roots, h = state
        plant, code, qair, reset = rows
        entering = jnp.where(reset, reset_roots, roots)
        new, pred = decode(p, norm, memory, entering, h, plant, code, qair, variant=variant)
        return (new, pred.roots, pred.end.humrel[-1]), pred

    return jax.lax.scan(jax.checkpoint(day), initial, (sample.plant, codes, sample.qair, year))[1]


def conditional(p, norm, s, reset_roots, initial_h, year, *, variant):
    y = prescribed(p, norm, s, reset_roots, initial_h, year, variant=variant)
    terms = decoder.losses(y, s.target, norm, s.moisture, s.roots)
    miss = jnp.sum((y.end.humrel > 1e-8) != (s.target.humrel > 1e-8))
    support = jnp.sum((y.roots > 0) != (s.roots > 0))
    return terms.mean(), (terms, jnp.stack((miss, support)))


def encode(p, norm, days, *, variant):
    if days.met.ndim != 3 or days.met.shape[1:] != (48, 13):
        raise ValueError("expected consecutive DIM2 days")
    code = network.encode(p, norm, net.atmosphere(days), variant=variant)
    return base.Atmosphere(days.air, code, days.new_year, days.end_clock)


def signed_living(site, state, params, day, fields):
    """The signed_rooted.advance path, using the unmodified canopy and signed debit."""
    x = daily_canopy.evaluate(site, state.plant, day.air, state.inundation, fields.humrel, fields.qsurf)
    f = compact_carbon.CompactCarbonForcing(x.gpp, day.air.temp_air, fields.growth, fields.stempdiag, fields.shumdiag)
    plant, c = negative_gpp.carbon_step(state.plant, f, params, site.geometry)
    checkify.check(c.valid, "unsupported plant transition at {clock} gpp={gpp}", clock=day.end_clock, gpp=c.gpp)
    checkify.check(jnp.abs(c.balance) < 1e-8, "live carbon balance")
    d = base.Record(
        jnp.stack((c.gpp, c.npp, c.agb, c.bgb, c.resp_maint, c.resp_growth)),
        c,
        state.inundation,
        day.end_clock,
        x.assimilate.sum(),
        jnp.sum((fields.humrel > 1e-8) & (day.air.swdown > 1e-8)),
        jnp.mean(fields.humrel),
        jnp.sum(x.gsmean),
        jnp.min(fields.qsurf),
        jnp.min(fields.stempdiag),
    )
    return plant, d, x


def scan(site, initial, params, encoded, p, norm, *, variant, signed=True, trace=False, remat=False):
    """Carry every ecological and neural state. Only the input weather has been encoded."""
    if params.shape != (4,) or encoded.end_clock.ndim != 1 or not encoded.end_clock.size:
        raise ValueError("expected four parameters and a nonempty trajectory")
    checkify.check(
        jnp.all(site.heat.njsc == 2)
        & (site.initial_roots[0] == 0.0)
        & jnp.all(site.initial_roots >= 0.0)
        & (jnp.abs(site.initial_roots.sum() - 1.0) < 1e-10),
        "requires verified USDA2 root configuration",
    )
    living = signed_living if signed else base.living

    def step(old, day):
        state = base.opening(site, old, day)
        roots = jnp.where(day.new_year, site.initial_roots, state.roots)
        plant = net.dawn(site, state.plant, state.inundation, day.new_year)
        memory, pred = decode(
            p, norm, state.memory, roots, state.humrel, plant, day.code, day.air.qair, variant=variant
        )
        y = pred.end
        checkify.check(
            jnp.all(jnp.isfinite(memory))
            & jnp.all(jnp.isfinite(y.qsurf))
            & jnp.all(y.qsurf >= 0)
            & jnp.all(jnp.isfinite(y.humrel))
            & jnp.all(jnp.isfinite(pred.logit))
            & jnp.all(pred.roots >= 0)
            & (jnp.abs(pred.roots.sum() - 1.0) < 1e-10)
            & jnp.all((roots != 0.0) | (pred.roots == 0.0)),
            "invalid predicted profile or root support at {clock}",
            clock=day.end_clock,
        )
        fields = net.inlet(y, state.humrel, state.qsurf)
        updated, daily, canopy = living(site, state, params, day, fields)
        new = rooted_model.State(
            updated, memory, y.humrel[-1], y.qsurf[-1], state.inundation, day.end_clock, pred.roots
        )
        return new, (daily, pred, canopy) if trace else daily

    return jax.lax.scan(jax.checkpoint(step) if remat else step, initial, encoded)


def integrate(site, column, params, days, p, norm, *, variant, signed=True, trace=False, remat=False):
    return scan(
        site,
        rooted_model.begin(p, column),
        params,
        encode(p, norm, days, variant=variant),
        p,
        norm,
        variant=variant,
        signed=signed,
        trace=trace,
        remat=remat,
    )


def objective(p, norm, site, column, params, days, target, *, variant):
    """Use the original 15 loss terms and signed training checks, with no intermediate restart."""
    _, (daily, pred, _) = integrate(site, column, params, days, p, norm, variant=variant, trace=True, remat=True)
    checkify.check(
        jnp.all(daily.carbon.valid) & jnp.all(jnp.abs(daily.carbon.balance) < 1e-8),
        "invalid daily plant or live carbon",
    )
    loss, (parts, stats) = projection_fit.original(daily, pred, target, norm)
    summary = jnp.concatenate((stats, (daily.obs[:, 0] < 0).sum()[None]))
    return loss, (parts, summary)
