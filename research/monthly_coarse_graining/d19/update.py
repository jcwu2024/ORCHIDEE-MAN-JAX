"""D19 masked update. Global clipping once, per-name rates after clipping."""

from functools import partial

import jax
import jax.numpy as jnp
from jax.experimental import checkify

from .. import forge_bench
from ..d17 import engine
from ..d18 import replay
from . import objective


def norms(unpack, g):
    p = unpack(g)
    (w1, b1), (w2, b2) = p.pop("correction")

    def norm(parts):
        return jnp.sqrt(sum(jnp.sum(jnp.square(x)) for x in jax.tree.leaves(parts)))

    return jnp.stack((norm(p), norm((w1, b1)), norm((w2[:, :11], b2[:11])), norm((w2[:, 11], b2[11]))))


def run(unpack, new, decay, state, norm, batch, mask, rates, weights, truth_start, *, old_loss=False):
    """Weights is fixed to 5 x 20% in training. Unit vectors are probe-only."""

    def loss(vector, mc):
        initial = batch.initial
        initial = initial._replace(boundary=initial.boundary._replace(mc=mc))
        examples = batch._replace(initial=initial)
        member = partial(objective.member, old_loss=old_loss)
        err, (terms, aux) = jax.vmap(checkify.checkify(member), in_axes=(None, None, 0, 0, 0, 0, 0, 0, 0))(
            unpack(vector), norm, *examples, truth_start
        )
        return ((terms * mask[:, None]).sum(0) / mask.sum()) @ weights, (err, terms, aux)

    (value, (err, terms, aux)), (g, d0) = jax.value_and_grad(loss, (0, 1), has_aux=True)(
        state.weights, batch.initial.boundary.mc
    )
    end, stocks, truth, budget, events, detail, mae, lai = aux
    rates_by_name = jnp.where(new, rates[1], rates[0])
    info, clipped = replay.step_report(state, g, rates_by_name, decay)
    proposal, delta = replay.adam(state, clipped, rates_by_name, decay)
    partial_norms = norms(unpack, g)
    member_ok = (
        jax.vmap(engine.finite)((end, terms, stocks, truth, budget, d0, detail, mae, lai))
        & (budget.max(1) < 1e-8)
        & (end.clock == batch.days.end_clock[:, -1])
    )
    ok = (
        engine.finite((value, g, info["native"], info["scaled"], proposal, delta, partial_norms))
        & jnp.all(member_ok)
        & (info["scaled"] > 0)
        & jnp.all(rates > 0)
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
        subterms=detail,
        mae=mae,
        annual_lai=lai,
        grad_parts=partial_norms,
    )
    return err, report, g, d0, clipped, proposal, end


def build(runner, state, data, *, old_loss=False):
    def step(s, n, b, m, r, w, t):
        return run(runner.unpack, runner.new, runner.decay, s, n, b, m, r, w, t, old_loss=old_loss)

    b, mask, truth = data[:3]
    args = (state, runner.norm, b, mask, jnp.ones(2, dtype=jnp.float64), jnp.ones(5, dtype=jnp.float64), truth)
    exe, report = forge_bench.build(jax.jit(step), args)
    print("compiled D19", runner.size, "parity" if old_loss else "C+feedback", report, flush=True)
    return exe, report
