"""Equal-variable/term reductions, full reverse mode through one five-year window."""

from functools import partial

import jax
import jax.numpy as jnp
from jax.experimental import checkify

from .. import carbon_pilot
from . import model, network
from .c_config import GROUPS, SCALE
from .c_config import WEIGHTS as WEIGHTS

NAMES = GROUPS
REPLAY = ("nested", "segment73")


def penalty(delta, scale):
    # Pseudo-Huber with unit transition. Rationalize around 0.
    z = delta / jnp.asarray(scale)
    return ((z * z) / (1 + jnp.sqrt(1 + z * z))).mean()


def daily(exchange, obs, target):
    b = exchange.end
    y = exchange.fields
    physical = jnp.stack(
        (
            penalty(b.mc - target.moisture, SCALE["moisture"]),
            penalty(b.ptn - target.temperature, SCALE["temperature"]),
            penalty(b.roots - target.roots, SCALE["roots"]),
            penalty(b.us - target.us, SCALE["us"]),
            penalty(b.store - target.store, SCALE["store"]),
            penalty(b.snow - target.swe, SCALE["swe"]),
        )
    ).mean()
    process = jnp.stack(
        (
            penalty(y.humrel - target.supply, SCALE["supply"]),
            penalty(y.qsurf - target.qsurf, SCALE["qsurf"]),
            penalty(y.shumdiag - target.wetness, SCALE["wetness"]),
            penalty(y.stempdiag - target.soil_k, SCALE["soil_k"]),
            penalty(exchange.surface - target.surface_k, SCALE["surface_k"]),
            penalty(y.growth - target.growth, SCALE["growth"]),
            *(
                penalty(exchange.flux[:, i] - target.flux[:, i], s)
                for i, s in enumerate((SCALE["wet"], SCALE["bare"], SCALE["transpir"]))
            ),
            *(
                penalty(exchange.routes[i] - target.routes[i], s)
                for i, s in enumerate((SCALE["runoff"], SCALE["drainage"]))
            ),
        )
    ).mean()
    flux = penalty(
        (obs - target.obs)[jnp.array([0, 1, 4, 5])],
        (SCALE["gpp"], SCALE["npp"], SCALE["resp_maint"], SCALE["resp_growth"]),
    )
    return jnp.stack((physical, process, flux))


def member(p, norm, site, initial, params, seed, days, target, *, replay="nested"):
    """Only this loss wrapper sees future targets. Their values never enter model.advance."""
    if days.end_clock.shape != (1825,):
        raise ValueError("one contiguous 365 x 5 block")
    model.check_start(site, initial, params)
    checkify.check((initial.clock % 87600 == 0) & (initial.clock + 87600 == days.end_clock[-1]), "five-year clock")

    def day_step(state, row):
        day, label = row
        end, rec, x = model.advance(p, norm, site, state, params, seed, day)
        terms = daily(x, rec.obs, label)
        disagreements = jnp.stack(
            (
                ((x.fields.humrel > 1e-8) != (label.supply > 1e-8)).sum(),
                jnp.any(rec.root_support != (label.roots != 0)),
                rec.limited,
                rec.obs[0] < 0,
            )
        )
        return end, (terms, rec.obs, rec.balance, disagreements)

    def span(state, block, step):
        weather, labels = block
        encoded = network.atmosphere(p, norm, weather)
        return jax.lax.scan(step, state, (encoded, labels))

    def year_step(state, year):
        if replay == "nested":
            end, (terms, obs, budget, counts) = span(state, year, jax.checkpoint(day_step))
        else:
            # A continuous state and its cotangent cross every boundary. Retain
            # the within-segment intermediates on replay instead of re-running
            # one more forward calculation per day. No stop_gradient here.
            blocks = jax.tree.map(lambda x: x.reshape(5, 73, *x.shape[1:]), year)
            end, parts = jax.lax.scan(jax.checkpoint(lambda s, b: span(s, b, day_step)), state, blocks)
            terms, obs, budget, counts = jax.tree.map(lambda x: x.reshape(365, *x.shape[2:]), parts)
        return end, (terms.mean(0), obs[-1, 2:4], budget.max(0), counts.sum(0))

    if replay not in REPLAY:
        raise ValueError("unknown reverse-mode schedule")
    years = jax.tree.map(lambda a: a.reshape(5, 365, *a.shape[1:]), (days, target))
    year_fn = jax.checkpoint(year_step) if replay == "nested" else year_step
    end, (terms, stocks, ledger, counts) = jax.lax.scan(year_fn, initial, years)
    origin = carbon_pilot.biomass(initial.plant.carbon)
    truth = target.obs[364::365, 2:4]
    error = stocks - truth
    # The initial inventory is common. Internal annual increments distinguish
    # a drift from a persistent offset even at equal final inventory error.
    growth = jnp.diff(jnp.concatenate((origin[None], stocks)), axis=0)
    expected = jnp.diff(jnp.concatenate((origin[None], truth)), axis=0)
    metrics = jnp.concatenate(
        (
            terms.mean(0),
            jnp.stack(
                (
                    penalty(error, (SCALE["AGB"], SCALE["BGB"])),
                    penalty(growth - expected, (SCALE["dAGB"], SCALE["dBGB"])),
                )
            ),
        )
    )
    checkify.check(jnp.all(jnp.isfinite(metrics)) & (end.clock == days.end_clock[-1]), "loss or end clock")
    return metrics, (end, stocks, truth, ledger.max(0), counts.sum(0))


def objective(p, norm, batch, valid, weights, *, replay="nested"):
    fn = partial(member, replay=replay)
    err, (terms, aux) = jax.vmap(checkify.checkify(fn), in_axes=(None, None, 0, 0, 0, 0, 0, 0))(p, norm, *batch)
    # Tail padding duplicates an actual member; losses/counts include only real windows.
    reduced = (terms * valid[:, None]).sum(axis=0) / valid.sum()
    return reduced @ weights, (err, terms, aux)
