"""Batch the station dimension, detach only between segments, and average before clipping."""

from functools import lru_cache, partial
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np
import optax
from jax.experimental import checkify

from . import forge_method as method
from . import forge_pool as spec
from . import multisoil_net
from .delivery_capture import verify


def item(x, stage):
    mode = "conditional" if stage == "P" else "joint"
    return jax.tree.map(np.asarray, multisoil_net.item(x, mode))


def stack(*rows):
    return jax.tree.map(lambda *a: np.stack(a), *rows)


def window(rows, stage, offset, length, previous):
    """Slice host-backed examples. A non-initial window cannot silently use a cold restart."""
    cold = offset == 0
    verify(cold == (previous is None) and rows and offset >= 0 and length > 0, "invalid window carry")
    until = offset + length

    def at(x):
        verify(x.shape[0] >= until, "truncated input")
        return x[offset:until]

    if stage == "P":
        samples, entering, reset, supply, flags, soils = zip(*rows, strict=True)
        seq = [type(s)(s.initial, *jax.tree.map(at, s[1:])) for s in samples]
        if cold:
            # Placeholder memory is ignored when cold. Initial encoding stays inside AD.
            previous = (np.zeros((len(rows), 96)), stack(*entering), stack(*supply))
        return (
            stack(*seq),
            previous,
            stack(*reset),
            stack(*(at(t) for t in flags)),
            stack(*soils),
            np.full(len(rows), cold, dtype=bool),
        )
    verify(stage in ("J", "F") and offset % 365 == length % 365 == 0, "joint calendar")
    sites, columns, params, seeds, days, targets = zip(*rows, strict=True)
    return (
        stack(*sites),
        stack(*columns) if cold else previous,
        stack(*params),
        stack(*seeds),
        stack(*(jax.tree.map(at, x) for x in days)),
        stack(*(jax.tree.map(at, t) for t in targets)),
    )


def objective(stage, cold):
    """Check each station's primal, including nested scans, before differentiation."""
    single = method.conditional if stage == "P" else partial(method.joint, cold=cold)
    checked = checkify.checkify(single)

    def batch(p, norm, inputs):
        err, (losses, (state, terms, stats)) = jax.vmap(checked, in_axes=(None, None) + (0,) * len(inputs))(
            p, norm, *inputs
        )
        return losses.mean(), (err, losses, state, terms, stats)

    return batch


@lru_cache(maxsize=4)
def segment(stage, cold):
    grad = jax.value_and_grad(objective(stage, cold), has_aux=True)

    @jax.jit
    def run(p, norm, inputs, acc):
        (mean, (error, losses, end, terms, stats)), g = grad(p, norm, inputs)
        # A new AD invocation takes this state as data. No hidden gradient across boundaries.
        updated = jax.tree.map(jnp.add, acc, g)
        valid = jnp.isfinite(mean) & jnp.all(jnp.isfinite(stats)) & jnp.all(jnp.isfinite(terms))
        return error, valid, losses, end, terms, stats, updated

    return run


def optimizer(stage):
    return optax.chain(optax.clip_by_global_norm(1.0), optax.adam(spec.STAGES[stage][4]))


@lru_cache(maxsize=3)
def apply(stage):
    tx = optimizer(stage)

    @jax.jit
    def update(p, opt, acc, count):
        g = jax.tree.map(lambda a: a / count, acc)
        delta, moments = tx.update(g, opt, p)
        new = optax.apply_updates(p, delta)
        gn, dn = optax.tree.norm(g), optax.tree.norm(delta)
        finite = jnp.all(jnp.stack([jnp.all(jnp.isfinite(x)) for x in jax.tree.leaves((new, moments, gn, dn))]))
        return finite, new, moments, gn, dn

    return update


def checked(output):
    error, valid, loss, state, terms, stats, g = jax.block_until_ready(output)
    error.throw()
    if not bool(valid):
        raise FloatingPointError("nonfinite primal or process diagnostics")
    return loss, state, terms, stats, g


def commit_update(stage, p, opt, acc, count):
    verify(type(count) is int and count > 0, "gradient denominator")
    ok, new, moments, gn, dn = jax.block_until_ready(apply(stage)(p, opt, acc, count))
    if not bool(ok):
        raise FloatingPointError("nonfinite gradient, update or optimizer state")
    return new, moments, float(gn), float(dn)


def accumulate(p, opt, norm, rows, stage, previous, offset, *, count=None):
    """One optimizer opportunity. Device outputs are synchronized before committing."""
    _, length, segments, _, _ = spec.STAGES[stage]
    n = segments if count is None else count
    verify(type(n) is int and 0 < n <= segments, "window count")
    acc = jax.tree.map(jnp.zeros_like, p)
    losses, terms, stats = [], [], []
    pack_s = transfer_s = compute_s = 0.0
    for i in range(n):
        t = perf_counter()
        k = offset + i * length
        inputs = window(rows, stage, k, length, previous)
        pack_s += perf_counter() - t
        t = perf_counter()
        inputs = jax.block_until_ready(jax.device_put(inputs))
        transfer_s += perf_counter() - t
        t = perf_counter()
        fn = segment(stage, stage != "P" and k == 0)
        loss, previous, parts, values, acc = checked(fn(p, norm, inputs, acc))
        losses.append(np.asarray(loss))
        terms.append(np.asarray(parts))
        stats.append(np.asarray(values))
        compute_s += perf_counter() - t
    t = perf_counter()
    new, moments, gn, dn = commit_update(stage, p, opt, acc, n)
    report = dict(
        begin=offset + 1,
        end=offset + n * length,
        segments=n,
        loss=np.mean(losses, axis=0).tolist(),
        parts=np.mean(terms, axis=(0, 1)).tolist(),
        diagnostics=np.asarray(stats).tolist(),
        grad_norm=gn,
        step_norm=dn,
        pack_s=pack_s,
        transfer_s=transfer_s,
        compute_s=compute_s,
        adam_s=perf_counter() - t,
    )
    return new, moments, previous, report
