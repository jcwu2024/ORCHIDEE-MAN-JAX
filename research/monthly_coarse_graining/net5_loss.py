"""D8 single intervention on the original D7 checked, joint objective."""

from . import checked_fit, large_loss, projection_fit

WEIGHT = 1 / 5
FLOOR = 0.25
FRACTION = 0.10


def changes(obs):
    """46 signed differences between year ends, including the cold opening stock."""
    import jax.numpy as jnp

    if obs.shape != (50 * 365, 6):
        raise ValueError("D8 requires all 50 no-leap years and six columns")
    stock = obs[364::365, 2:4]
    endpoints = jnp.concatenate((jnp.zeros_like(stock[:1]), stock))
    return endpoints[5:] - endpoints[:-5]


def increments(actual, ref):
    import jax.numpy as jnp
    from optax import huber_loss

    y = changes(ref)
    scale = jnp.maximum(FLOOR, FRACTION * jnp.sqrt(jnp.mean(y**2, axis=0)))
    return huber_loss((changes(actual) - y) / scale).mean(axis=0), scale


def objective(p, norm, site, column, params, seed, days, target):
    """Same physical scan, carbon checks, original loss and summaries as large_loss.objective."""
    import jax.numpy as jnp
    from jax.experimental import checkify

    if "soil" not in p:
        raise ValueError("D7 soil projection required")
    _, (daily, pred) = large_loss.unroll(p, norm, site, column, params, seed, days)
    checkify.check(
        jnp.all(daily.carbon.valid) & jnp.all(jnp.abs(daily.carbon.balance) < 1e-8),
        "invalid daily plant or live carbon",
    )
    loss, (parts, stats) = projection_fit.original(daily, pred, target, norm)
    summary = jnp.concatenate((stats, (daily.obs[:, 0] < 0).sum()[None]))
    added, scale = increments(daily.obs, target.obs)
    return loss + WEIGHT * added.mean(), (parts, summary, added, scale)


def checked():
    return checked_fit.preserve_checks(objective)
