"""B24b: layer-width supervision of the LAI used by unchanged daily canopy physics."""

from pathlib import Path

import numpy as np

from . import bridge_pair_objective as pair
from .delivery_capture import verify

PLAN = Path(__file__).with_name("BRIDGE_LEAF_PROTOCOL.md")
PLAN_SHA = "c7d2da5206247834dae1a26b8463cd3c9b3b511ced2f7cb73fdbed9d4769f688"
WEIGHTS = {"control": (0, 0), "leaf": (1, 0), "leaf_pair": (1, 1)}
N = pair.N


def unroll(p, norm, site, column, params, days, trace):
    """Expose dawn LAI as a seventh diagnostic. Inputs contain no teacher state."""
    import jax
    import jax.numpy as jnp
    from jax.experimental import checkify

    from . import signed_rooted as model

    verify(params.shape == (4,) and days.end_clock.ndim == 1 and days.end_clock.size, "B24b parameter and time axes")
    checkify.check(
        jnp.all(site.heat.njsc == 2)
        & (site.initial_roots[0] == 0.0)
        & jnp.all(site.initial_roots >= 0.0)
        & (jnp.abs(site.initial_roots.sum() - 1.0) < 1e-10),
        "B24b requires verified USDA2 root configuration",
    )
    encoded = model.model.encode(p, norm, days)

    def step(state, day):
        new, out = model.advance(site, state, params, day, p, norm, trace=trace)
        if trace:
            daily, pred, _ = out
            saved = daily, pred
        else:
            saved = out
        return new, (saved, state.plant.lai, new.plant.carbon[0])

    end, (out, lai, carbon) = jax.lax.scan(
        jax.checkpoint(step) if trace else step, model.model.begin(p, column), encoded
    )
    gap = jnp.max(jnp.abs(jnp.append(lai[1:], end.plant.lai) - 0.0153 * carbon))
    checkify.check(
        (lai[0] == column.plant.lai) & (gap <= 1e-10) & jnp.all(lai >= 0.0) & jnp.all(jnp.isfinite(lai)),
        "B24b dawn or leaf pool disagreement",
    )
    return end, out, lai, gap


def forward(p, norm, site, column, params, days):
    import jax.numpy as jnp

    end, daily, lai, _ = unroll(p, norm, site, column, params, days, False)
    return jnp.column_stack((daily.obs, lai)), end


def index(lai, table):
    import jax.numpy as jnp

    return jnp.sum(lai[..., None] >= table[:-1], axis=-1) - 1


def terms(x, y, x0, y0, table):
    """Same arm versus physics, then the change relative to this site's base arm."""
    import jax.numpy as jnp
    import optax

    width = jnp.diff(table)
    w = width[index(y, table)]
    w0 = width[index(y0, table)]
    level = optax.huber_loss((x - y) / w).mean()
    response = optax.huber_loss(((x - x0) - (y - y0)) / w0).mean()
    return jnp.stack((level, response))


def contribution(values, base, weights):
    """The original five-arm driver divides summed gradients by five once."""
    import jax.numpy as jnp

    return weights[0] * values[0] + jnp.where(base, 0.0, (N / (N - 1)) * weights[1] * values[1])


def objective(p, norm, site, column, params, days, target, ref, truth, adjoint, base, coeff, weights):
    import jax.numpy as jnp
    from jax.experimental import checkify

    from . import projection_fit, training_probe

    _, (daily, pred), x, gap = unroll(p, norm, site, column, params, days, True)
    checkify.check(
        jnp.all(daily.carbon.valid) & jnp.all(jnp.abs(daily.carbon.balance) < training_probe.ATOL),
        "invalid daily plant or live carbon",
    )
    carbon = target._replace(obs=target.obs[:, :6])
    original, (parts, stats) = projection_fit.original(daily, pred, carbon, norm)
    stats = jnp.concatenate((stats, (daily.obs[:, 0] < 0).sum()[None]))
    term, diag = pair.pair(daily.obs, carbon.obs, ref[:, :6], truth[:, :6], base)
    table = site.exchange.parameters["lai_light"].laitab
    y = target.obs[:, 6]
    extra = terms(x, y, ref[:, 6], truth[:, 6], table)
    loss = original + jnp.where(base, N * coeff[0] * term, (N / (N - 1)) * coeff[1] * term)
    loss = loss + contribution(extra, base, weights)
    # The trace of the base forecast is recomputed. Only this term carries
    # the four other arms' derivatives. It does not enter the reported loss.
    carrier = jnp.vdot(daily.obs, adjoint[:, :6]) + jnp.vdot(x, adjoint[:, 6])
    obs = jnp.column_stack((daily.obs, x))
    diagnostics = jnp.stack((loss, extra[0], extra[1], gap, jnp.sum(index(x, table) != index(y, table))))
    return loss + jnp.where(base, carrier, 0.0), ((obs, original, parts, stats, term, diag), diagnostics)


def kernels():
    import jax

    from . import checked_fit

    return forward, jax.value_and_grad(checked_fit.preserve_checks(objective), argnums=(0, 7), has_aux=True)


def numpy_terms(actual, target, table, mode):
    """Recompute both terms and the summed base-arm LAI cotangent independently."""
    x, y, table = map(np.asarray, (actual, target, table))
    verify(
        x.ndim == 2
        and x.shape == y.shape
        and x.shape[0] == N
        and x.shape[1] > 0
        and table.shape == (21,)
        and table[0] == 0.0
        and np.all(np.diff(table) > 0)
        and all(np.isfinite(a).all() and np.all(a >= 0) for a in (x, y, table)),
        "B24b LAI inputs",
    )
    a, b = (np.searchsorted(table[:-1], z, side="right") for z in (x, y))
    w = table[b] - table[b - 1]
    diff = x - y
    dx = (diff - diff[0]) / w[0]

    def huber(error):
        clipped = np.minimum(np.abs(error), 1.0)
        return (clipped * (np.abs(error) - 0.5 * clipped)).mean(axis=1)

    response = huber(dx)
    level = huber(diff / w)
    error = np.abs(diff).mean(axis=1)
    adj = -N * WEIGHTS[mode][1] * np.clip(dx[1:], -1, 1).mean(axis=0) / (x.shape[1] * w[0])
    return dict(level=level, response=response, lai_mae=error, wrong_days=(a != b).sum(axis=1), adj=adj)
