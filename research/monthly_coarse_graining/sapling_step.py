"""D14 joint and conditional kernels. Independent differentiated losses, one Adam per model."""

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
import optax
from jax.experimental import checkify

from . import forge_method as method
from . import forge_steps as old
from .delivery_capture import verify


def increment(end, truth, anchor, reference):
    """The start is fixed under annual truncation. The predicted end stays on the AD tape."""
    delta = (end - jax.lax.stop_gradient(anchor)) - (truth - reference)
    scale = jnp.maximum(0.25, 0.1 * jnp.abs(truth - reference))
    return optax.huber_loss(delta / scale)


def joint(p, norm, site, previous, params, seed, days, target, anchor, reference, weight, *, cold):
    loss, (state, terms, stats) = method.joint(p, norm, site, previous, params, seed, days, target, cold=cold)
    penalty = increment(stats[2:4], target.obs[-1, 2:4], anchor, reference)
    return loss + weight * penalty.mean(), (state, jnp.concatenate((terms, penalty)), stats)


def batch(conditional, cold):
    """Same station reduction as D10. The outer model dimension is never reduced."""
    if conditional:
        fn = old.objective("P", False)
        return lambda p, norm, inputs, anchor, reference, weight: fn(p, norm, inputs)
    checked = checkify.checkify(partial(joint, cold=cold))

    def objective(p, norm, inputs, anchor, reference, weight):
        axes = (None, None) + (0,) * len(inputs) + (0, 0, None)
        error, (losses, (end, terms, stats)) = jax.vmap(checked, in_axes=axes)(
            p, norm, *inputs, anchor, reference, weight
        )
        return losses.mean(), (error, losses, end, terms, stats)

    return objective


def differentiate(conditional, cold, parallel):
    grad = jax.value_and_grad(batch(conditional, cold), has_aux=True)

    def single(p, norm, inputs, anchor, reference, weight, acc):
        (loss, (error, losses, end, terms, stats)), g = grad(p, norm, inputs, anchor, reference, weight)
        valid = jnp.isfinite(loss) & jnp.all(jnp.isfinite(stats)) & jnp.all(jnp.isfinite(terms))
        return error, valid, losses, end, terms, stats, jax.tree.map(jnp.add, acc, g)

    if not parallel:
        return jax.jit(single)
    # One common cold column. After Jan 1 each lane owns its entire previous state.
    axes = (None, None if cold else 0, None, None, None, None)
    return jax.jit(jax.vmap(single, in_axes=(0, None, axes, 0, None, None, 0)))


def optimizer(rate):
    return optax.chain(optax.clip_by_global_norm(1.0), optax.adam(rate))


def update(rate, parallel):
    tx = optimizer(rate)

    def decide(p, m, acc, n, alive):
        grad = jax.tree.map(lambda x: x / n, acc)
        change, after = tx.update(grad, m, p)
        q = optax.apply_updates(p, change)
        gn, dn = optax.tree.norm(grad), optax.tree.norm(change)
        finite = jnp.all(jnp.stack([jnp.all(jnp.isfinite(x)) for x in jax.tree.leaves((q, after, gn, dn))]))
        valid = alive & finite

        def select(new, old):
            return jnp.where(valid, new, old)

        return valid, jax.tree.map(select, q, p), jax.tree.map(select, after, m), gn, dn

    if parallel:
        decide = jax.vmap(decide, in_axes=(0, 0, 0, None, 0))
    return jax.jit(decide)


def host_window(rows, phase, day, memory):
    """The previous device state is inserted after transfer, including for warm P windows."""
    phase = "F" if phase == "A" else phase
    length = 73 if phase == "P" else 365
    vals = old.window(rows, phase, day, length, () if day else None)
    if phase == "P" and not day:
        blank, root, h = vals[1]
        carry = (np.zeros((len(rows), memory), dtype=blank.dtype), root, h)
        vals = vals[:1] + (carry,) + vals[2:]
    return vals


def split(tree, parallel, n):
    if not parallel:
        verify(n == 1, "scalar lane count")
        return [tree]
    return [jax.tree.map(lambda x: x[j], tree) for j in range(n)]


def joined(values, parallel):
    verify(len(values) == 1 or parallel, "need model axis")
    return jax.tree.map(lambda *v: jnp.stack(v), *values) if parallel else values[0]


def reasons(error, valid, parallel, n):
    # Convert the tiny check flags once. Do not fetch gradients or memory on the hot path.
    items = split(jax.device_get(error), parallel, n)
    ok = np.asarray(valid).reshape(n)
    return [e.get() or (None if v else "nonfinite loss, terms or diagnostics") for e, v in zip(items, ok, strict=True)]


def opening(previous, inputs):
    if previous is None:
        verify(bool(jax.tree.leaves(inputs[1])), "missing cold state")
        return inputs
    verify(not jax.tree.leaves(inputs[1]), "unexpected annual reset")
    return inputs[:1] + (previous,) + inputs[2:]


def evaluate(parallel, signed=True):
    from . import forge_forecast

    def predict(case, p, norm):
        state, daily, _ = forge_forecast.continuous(case, p, norm, signed=signed)
        return state, daily.obs[364::365, 2:4], daily.obs[:, 0].sum(), jnp.abs(daily.carbon.balance).max()

    each = jax.vmap(checkify.checkify(predict), in_axes=(0, None, None))
    if parallel:
        each = jax.vmap(each, in_axes=(None, 0, None))
    return jax.jit(each)
