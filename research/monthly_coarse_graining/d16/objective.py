"""D16 B training. Full five-year reverse mode over explicit ecological state."""

import jax
import jax.numpy as jnp
import optax
from jax.experimental import checkify

from .. import carbon_pilot, forge_method
from . import model

NAMES = ("state", "exchange", "carbon_flux", "stock", "one_year_growth", "five_year_growth")
WEIGHT = (1.0, 1.0, 1.0, 1.0, 0.5, 1.0)
OPTIMIZER = optax.chain(optax.clip_by_global_norm(1.0), optax.adam(1e-4))


def penalty(delta, scale):
    z = delta / jnp.asarray(scale)
    return (jnp.sqrt(1.0 + z * z) - 1.0).mean()


def daily(exchange, obs, target):
    b = exchange.end
    y = exchange.fields
    physical = jnp.stack(
        (
            penalty(b.mc - target.moisture, 0.05),
            penalty(b.ptn - target.temperature, 3.0),
            penalty(b.roots - target.roots, 0.10),
            penalty(b.us - target.us, 0.10),
            penalty(b.store - target.store, 0.10),
        )
    ).mean()
    process = jnp.stack(
        (
            penalty(y.humrel - target.supply, 0.2),
            penalty(y.qsurf - target.qsurf, 0.002),
            penalty(y.shumdiag - target.wetness, 0.2),
            penalty(y.stempdiag - target.soil_k, 3.0),
            penalty(exchange.surface - target.surface_k, 3.0),
            penalty(y.growth - target.growth, 0.2),
            penalty(exchange.flux - target.flux, (0.025, 0.06, 0.06)),
            penalty(exchange.routes - target.routes, (3.0, 3.0)),
        )
    ).mean()
    flux = penalty((obs - target.obs)[jnp.array([0, 1, 4, 5])], (2.0, 1.0, 1.0, 0.5))
    return jnp.stack((physical, process, flux))


def member(p, norm, site, initial, params, seed, days, target):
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

    def year_step(state, year):
        weather, labels = year
        encoded = forge_method.atmosphere(p, norm, weather)
        # Rematerialization is for memory only. There is no stop_gradient here.
        end, (terms, obs, budget, counts) = jax.lax.scan(jax.checkpoint(day_step), state, (encoded, labels))
        return end, (terms.mean(0), obs[-1, 2:4], budget.max(0), counts.sum(0))

    years = jax.tree.map(lambda a: a.reshape(5, 365, *a.shape[1:]), (days, target))
    end, (terms, stocks, ledger, counts) = jax.lax.scan(jax.checkpoint(year_step), initial, years)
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
                    penalty(error, (15.0, 7.5)),
                    penalty(growth - expected, (3.0, 1.5)),
                    penalty(growth.sum(0) - expected.sum(0), (10.0, 5.0)),
                )
            ),
        )
    )
    checkify.check(jnp.all(jnp.isfinite(metrics)) & (end.clock == days.end_clock[-1]), "loss or end clock")
    return metrics, (end, stocks, truth, ledger.max(0), counts.sum(0))


def objective(p, norm, batch, weights):
    err, (terms, aux) = jax.vmap(checkify.checkify(member), in_axes=(None, None, 0, 0, 0, 0, 0, 0))(p, norm, *batch)
    return (terms.mean(0) @ weights) / weights.sum(), (err, terms, aux)


def derivatives(p, norm, batch, weights):
    """Also expose the loss cotangent at the first morning, without differentiating labels."""

    def evaluate(params, mc):
        state = batch.initial
        state = state._replace(boundary=state.boundary._replace(mc=mc))
        return objective(params, norm, batch._replace(initial=state), weights)

    (loss, evidence), (grad, initial) = jax.value_and_grad(evaluate, (0, 1), has_aux=True)(p, batch.initial.boundary.mc)
    return loss, grad, initial, evidence


def propose(p, optimizer, grad):
    """Call after validating the batch. Do not accept nonfinite moments or weights."""
    updates, next_optimizer = OPTIMIZER.update(grad, optimizer, p)
    return optax.apply_updates(p, updates), next_optimizer
