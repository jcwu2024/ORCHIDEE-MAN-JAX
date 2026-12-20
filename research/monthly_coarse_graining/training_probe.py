"""Exact full-sequence derivatives for resource probes. No optimizer state is retained."""

from functools import partial

import numpy as np

from . import checked_fit, projection_fit, shared_fit
from .delivery_capture import verify

RATE = 0.00025
N_PARAM = 34512
ATOL = 1e-8


def chunks(x, block):
    import jax

    def split(a):
        if not a.ndim or block <= 0 or a.shape[0] % block:
            raise ValueError("block must tile the full trajectory")
        return a.reshape((-1, block, *a.shape[1:]))

    return jax.tree.map(split, x)


def unroll(p, norm, site, column, params, days, *, block=0, trace=True):
    """Keep the full adjoint across boundaries. No resetting, stop_gradient, or new forcing."""
    import jax

    from . import signed_rooted as model

    if not block:
        end, out = model.integrate(site, column, params, days, p, norm, trace=trace, remat=trace)
        return end, out[:2] if trace else out

    def span(state, part):
        encoded = model.model.encode(p, norm, part)
        state, out = model.scan(site, state, params, encoded, p, norm, trace=trace, remat=trace)
        return state, out[:2] if trace else out

    step = jax.checkpoint(span) if trace else span
    initial = model.model.begin(p, column)
    end, stack = jax.lax.scan(step, initial, chunks(days, block))
    return end, jax.tree.map(lambda a: a.reshape((-1, *a.shape[2:])), stack)


def objective(p, norm, site, column, params, days, target, *, block):
    import jax.numpy as jnp
    from jax.experimental import checkify

    _, (daily, pred) = unroll(p, norm, site, column, params, days, block=block)
    checkify.check(
        jnp.all(daily.carbon.valid) & jnp.all(jnp.abs(daily.carbon.balance) < ATOL),
        "invalid daily plant or live carbon",
    )
    loss, (parts, stats) = projection_fit.original(daily, pred, target, norm)
    summary = jnp.concatenate((stats, (daily.obs[:, 0] < 0).sum()[None]))
    return loss, (parts, summary)


def forward(p, norm, site, column, params, days, *, block):
    """No targets. Check all steps, and return the six daily quantities and full terminal state."""
    end, daily = unroll(p, norm, site, column, params, days, block=block, trace=False)
    return daily.obs, end


def kernel(*, gradient, legacy, block, vector):
    import jax

    if legacy and (block or vector):
        raise ValueError("the original control is serial and unblocked")
    if gradient:
        fn = partial(checked_fit.objective, mode="checked_control") if legacy else partial(objective, block=block)
        one = jax.value_and_grad(checked_fit.preserve_checks(fn), has_aux=True)
    else:
        one = partial(forward, block=block)
    if not vector:
        return one
    n = 5 if gradient else 4
    return jax.vmap(one, in_axes=(None, None) + (0,) * n)


def finite_rows(outputs):
    """Small host-side diagnostics and per-example gradient checks precede any update."""
    import jax

    rows = []
    for (loss, (parts, summary)), grad in outputs:
        scalar, values, stats = jax.device_get((loss, parts, summary))
        verify(np.isfinite(scalar) and np.isfinite(values).all() and np.isfinite(stats).all(), "nonfinite objective")
        verify(values.shape in ((15,), (17,)) and stats.shape in ((9,), (10,)), "objective diagnostics")
        verify(0 <= stats[7] < ATOL, "live carbon balance")
        rows.append((np.asarray(scalar), values[:15], stats[:9]))
    verify(bool(rows), "empty batch")
    return tuple(np.stack(a) for a in zip(*rows, strict=True))


def optimizer():
    import jax
    import jax.numpy as jnp
    import optax

    init, update = shared_fit.optimizer(RATE)

    @jax.jit
    def average(gs):
        norms = jnp.stack([optax.tree.norm(g) for g in gs])
        g = jax.tree.map(lambda *a: sum(a) / len(a), *gs)
        return g, jnp.all(jnp.isfinite(norms)) & jnp.isfinite(optax.tree.norm(g))

    def step(p, moments, outputs):
        diagnostics = finite_rows(outputs)
        gradients = tuple(g for _, g in outputs)
        avg, ok = average(gradients)
        verify(bool(ok), "nonfinite gradient")
        new, adam, gn, dn = jax.block_until_ready(update(p, moments, avg))
        verify(np.isfinite(float(gn)) and np.isfinite(float(dn)), "nonfinite optimizer")
        return diagnostics, gradients, avg, new, adam

    return init, step


def batch_layout(items, vector):
    """Separate physical forecast arguments so forecasts cannot receive any labels."""
    import jax

    if vector:
        items = (jax.tree.map(lambda *xs: np.stack(xs), *items),)
    return jax.block_until_ready(jax.device_put(items))


def call(exe, initial, batch, vector, pool=None):
    """All checkify errors must be surfaced, even if only one row is invalid."""
    import jax

    def one(item):
        error, out = jax.block_until_ready(exe(*initial, *item))
        error.throw()
        return out

    if vector:
        (item,) = batch
        out = one(item)
        return tuple(jax.tree.map(lambda a: a[i], out) for i in range(len(item[2])))
    if pool is not None:
        return tuple(pool.map(one, batch))
    return tuple(map(one, batch))


def corrupt(batch, vector, *, late):
    """Break a single, last example to ensure failure propagates through the whole batch."""
    import jax.numpy as jnp

    last = list(batch[-1])
    if late:
        days = last[3]
        clock = days.end_clock
        index = (-1, -1) if vector else -1
        last[3] = days._replace(end_clock=clock.at[index].add(48))
    else:
        site = last[0]
        njsc = site.heat.njsc
        broken = njsc.at[-1].set(0) if vector else jnp.zeros_like(njsc)
        last[0] = site._replace(heat=site.heat._replace(njsc=broken))
    return (*batch[:-1], tuple(last))


def snapshot(steps, forecasts):
    """Ephemeral control data. Include every network gradient, moment and terminal leaf."""
    import jax

    def flat(g):
        values = np.concatenate([np.asarray(x).ravel() for x in jax.tree.leaves(g)])
        verify(values.shape == (N_PARAM,) and values.dtype == np.float64, "full network vector")
        return values

    (loss, parts, stats), grads, avg, new, adam = jax.device_get(steps)
    obs, end = zip(*jax.device_get(forecasts), strict=True)
    rows = dict(
        loss=loss,
        parts=parts,
        stats=stats,
        gradient=np.stack([flat(g) for g in grads]),
        average=flat(avg),
        candidate=flat(new),
        obs=np.stack(obs),
    )
    for i, m in enumerate(jax.tree.leaves(adam)):
        rows[f"adam_{i}"] = np.asarray(m)
    for i, leaf in enumerate(zip(*(jax.tree.leaves(e) for e in end), strict=True)):
        rows[f"terminal_{i}"] = np.stack(leaf)
    verify(rows["obs"].shape[0] == len(grads) and all(np.isfinite(v).all() for v in rows.values()), "nonfinite state")
    return rows


def compare(ref, actual):
    """Strict absolute parity, with exact discrete values and daily flux signs."""
    verify(set(ref) == set(actual), "control fields")
    errors = {}
    for key, x in ref.items():
        y = actual[key]
        verify(x.shape == y.shape and x.dtype == y.dtype and np.isfinite(x).all() and np.isfinite(y).all(), key)
        if x.dtype.kind in "biu":
            verify(np.array_equal(x, y), "discrete " + key)
            diff = 0.0
        else:
            diff = float(np.max(np.abs(x - y), initial=0.0))
        label = key.split("_")[0]
        errors[label] = max(errors.get(label, 0.0), diff)
    exact = {
        "flux_sign": bool(
            np.array_equal(np.sign(ref["obs"][:, :, [0, 1, 4, 5]]), np.sign(actual["obs"][:, :, [0, 1, 4, 5]]))
        ),
        "counts": bool(np.array_equal(ref["stats"][:, [4, 5, 6, 8]], actual["stats"][:, [4, 5, 6, 8]])),
    }
    return dict(errors=errors, exact=exact, passed=bool(max(errors.values()) <= ATOL and all(exact.values())))
