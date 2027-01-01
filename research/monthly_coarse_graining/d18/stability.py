"""D18 proposal. Carry all physical states; bound recurrent derivatives on their two time scales.

Only the optimizer's reverse pass changes. This is a surrogate training derivative,
not the exact 50-year derivative of stock with respect to ecological parameters.
"""

import jax
import jax.numpy as jnp
from jax.experimental import checkify

from .. import carbon_pilot
from ..d17 import engine, model, network, objective
from ..d17.c_config import SCALE
from . import replay

# r04 found a >2e4 weight norm and a >2e6 inlet-store derivative even
# after bounding the fast recurrence at five days. Keep all 48 half-hours
# and the year-long carbon pathways, detach fast state at each midnight.
WATER_DAYS = 1
CARBON_DAYS = 365


def detach_if(tree, condition):
    return jax.tree.map(lambda x: jnp.where(condition, jax.lax.stop_gradient(x), x), tree)


def supervise(stocks, truth, own_start, truth_start):
    # Year 1 uses two different baselines when an autonomous path enters this window.
    # Preserve both ends of adjacent annual differences as outputs. Only the
    # state used for the next forecast receives the truncated cotangent.
    err = stocks - truth
    change = jnp.diff(jnp.concatenate((own_start[None], stocks)), axis=0)
    expected = jnp.diff(jnp.concatenate((truth_start[None], truth)), axis=0)
    return jnp.stack(
        (
            objective.penalty(err, (SCALE["AGB"], SCALE["BGB"])),
            objective.penalty(change - expected, (SCALE["dAGB"], SCALE["dBGB"])),
        )
    )


def member(p, norm, site, initial, params, seed, days, target, truth_start, cut, taps):
    model.check_start(site, initial, params)
    checkify.check((initial.clock % 87600 == 0) & (initial.clock + 87600 == days.end_clock[-1]), "five year clock")

    def day_step(old, row):
        day, label, tap = row
        # No resetting, no zeroing out of the values. All forecasts use the same model.advance.
        after_start = old.clock != initial.clock
        water = cut & after_start & (old.clock % (48 * WATER_DAYS) == 0)
        slow = cut & after_start & (old.clock % (48 * CARBON_DAYS) == 0)
        b = detach_if(old.boundary, water)
        plant = detach_if(old.plant, slow)
        if tap is not None:
            # Zero probes measure loss sensitivities to the *entering* state on each day.
            # Never fed a label. They do not exist in the production candidate path.
            b = jax.tree.map(lambda x, z: x + z, b, tap[0])
            plant = plant._replace(**{k: getattr(plant, k) + v for k, v in tap[1].items()})
        actual = old._replace(plant=plant, boundary=b)
        end, r, x = model.advance(p, norm, site, actual, params, seed, day)
        terms = objective.daily(x, r.obs, label)
        counts = jnp.stack(
            (
                ((x.fields.humrel > 1e-8) != (label.supply > 1e-8)).sum(),
                jnp.any(r.root_support != (label.roots != 0)),
                r.limited,
                r.obs[0] < 0,
            )
        )
        return end, (terms, r.obs, r.balance, counts)

    def year_step(state, row):
        weather, labels, sensitivity = row
        encoded = network.atmosphere(p, norm, weather)
        end, (terms, obs, budget, counts) = jax.lax.scan(
            jax.checkpoint(day_step), state, (encoded, labels, sensitivity)
        )
        return end, (terms.mean(0), obs[-1, 2:4], budget.max(0), counts.sum(0))

    years = jax.tree.map(lambda a: a.reshape(5, 365, *a.shape[1:]), (days, target, taps))
    end, (terms, stocks, ledger, counts) = jax.lax.scan(jax.checkpoint(year_step), initial, years)
    truth = target.obs[364::365, 2:4]
    origin = carbon_pilot.biomass(initial.plant.carbon)
    metrics = jnp.concatenate((terms.mean(0), supervise(stocks, truth, origin, truth_start)))
    checkify.check(engine.finite((metrics, stocks, end)) & (end.clock == days.end_clock[-1]), "loss or end clock")
    return metrics, (end, stocks, truth, ledger.max(0), counts.sum(0))


def differentiate(unpack, decay, state, norm, batch, mask, lr, weights, truth_start, cut, *, instrument=False):
    def loss(vector, mc, taps):
        initial = batch.initial
        initial = initial._replace(boundary=initial.boundary._replace(mc=mc))
        examples = batch._replace(initial=initial)
        axes = (None, None, 0, 0, 0, 0, 0, 0, 0, None, 0 if instrument else None)
        err, (terms, aux) = jax.vmap(checkify.checkify(member), in_axes=axes)(
            unpack(vector), norm, *examples, truth_start, cut, taps
        )
        return ((terms * mask[:, None]).sum(0) / mask.sum()) @ weights, (err, terms, aux)

    zeros = None
    if instrument:
        plant = {k: x for k, x in batch.initial.plant._asdict().items() if jnp.issubdtype(x.dtype, jnp.floating)}
        zeros = jax.tree.map(
            lambda v: jnp.zeros((v.shape[0], 1825, *v.shape[1:]), v.dtype), (batch.initial.boundary, plant)
        )
    (value, (err, terms, aux)), (g, d0, tau) = jax.value_and_grad(loss, (0, 1, 2), has_aux=True)(
        state.weights, batch.initial.boundary.mc, zeros
    )
    end, stocks, truth, budget, events = aux
    info, clipped = replay.step_report(state, g, lr, decay)
    proposal, delta = replay.adam(state, clipped, lr, decay)
    member_ok = (
        jax.vmap(engine.finite)((end, terms, stocks, truth, budget, d0))
        & (budget.max(1) < 1e-8)
        & (end.clock == batch.days.end_clock[:, -1])
    )
    # Scaled-clipping correctness alone cannot justify a batch. Keep the original
    # numerical safety rule *and* require finite states, loss, unscaled gradient and optimizer.
    ok = (
        engine.finite((value, g, info["native"], info["scaled"], proposal, delta))
        & jnp.all(member_ok)
        & (info["scaled"] > 0)
        & (lr > 0)
        & jnp.any(proposal.weights != state.weights)
    )
    report = dict(
        loss=value,
        components=terms,
        ledger=budget,
        clock=end.clock,
        prediction=stocks,
        reference=truth,
        events=events,
        member_ok=member_ok,
        optimizer=info,
        valid=ok,
        step=proposal.step,
    )
    return err, report, g, d0, clipped, proposal, end, tau
