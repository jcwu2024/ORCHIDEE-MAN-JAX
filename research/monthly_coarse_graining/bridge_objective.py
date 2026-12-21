"""B5 training losses, evaluated after the unchanged autonomous signed forecast."""

TERMS = ("support_duration", "root_weighted_amount", "lit_humidity")
COEFFICIENTS = {
    "control": (0.0, 0.0, 0.0),
    "water": (0.05, 0.05, 0.0),
    "humidity": (0.0, 0.0, 0.1),
    "both": (0.05, 0.05, 0.1),
}


def annual_support(wet, gate, initial):
    """Annual prefix of the layer-removal margins, plus the exact hard event.

    The maximum wet logit over entering rooted layers is already provided
    by rooted_boundary.uptake. When every such logit is nonpositive, roots
    persist. After the first removal the exact mask cannot recover this year.
    """
    import jax
    import jax.numpy as jnp

    n = wet.shape[0]
    if not n or n % 365 or wet.shape != (n, 48, 11) or gate.shape != (n, 48) or initial.shape != (11,):
        raise ValueError("expected whole 365-day years, 48 time steps and 11 soil layers")
    u = gate[..., None]
    margin = jnp.max(jnp.minimum(-wet, u), axis=1).reshape((-1, 365, 11))
    drop = jnp.any((wet <= 0) & (u > 0), axis=1).reshape(margin.shape)
    present = (initial > 0) & (jnp.cumsum(drop, axis=1) == 0)

    def update(worst, current):
        worst = jnp.maximum(worst, current)
        return worst, worst

    # Parallel across independent years. Keep the gradient to the most
    # consequential half-hour even if it was hundreds of days earlier.
    _, score = jax.lax.scan(update, jnp.full_like(margin[:, 0], -jnp.inf), jnp.swapaxes(margin, 0, 1))
    return jnp.swapaxes(score, 0, 1).reshape((n, 11)), present.reshape((n, 11))


def inlet_mask(swdown, humrel):
    """A step-end prediction may supply the next exchange, across midnight too."""
    import jax.numpy as jnp

    if swdown.shape != humrel.shape or swdown.ndim != 2 or swdown.shape[1] != 48:
        raise ValueError("expected aligned half-hour fields")
    next_light = jnp.concatenate((swdown.ravel()[1:] > 1.0e-8, jnp.array([False])))
    return next_light.reshape(humrel.shape) & (humrel > 1.0e-8)


def teacher_roots(initial, new_year, target):
    """Reconstruct layer weights for the amount label, checking the physical clock."""
    import jax
    import jax.numpy as jnp
    from jax.experimental import checkify

    from . import root_replay

    checkify.check(jnp.all(new_year == (jnp.arange(len(new_year)) % 365 == 0)), "B5 calendar")
    previous = jnp.concatenate((initial[None], target.roots[:-1]))
    entering = jnp.where(new_year[:, None], initial, previous)

    def step(old, row):
        roots, (h, g) = root_replay._step(old, row)
        return roots, (roots, h, g)

    end, (weights, h, g) = jax.vmap(lambda a, b: jax.lax.scan(step, a, b))(entering, target.end.shumdiag)
    checkify.check(
        jnp.all(target.roots >= 0)
        & jnp.all((end > 0) == (target.roots > 0))
        & jnp.all(jnp.abs(end - target.roots) <= 1.0e-8)
        & jnp.all(jnp.abs(h - target.end.humrel) <= 1.0e-8)
        & jnp.all(jnp.abs(g - target.end.growth) <= 1.0e-8),
        "B5 teacher root or supply mismatch",
    )
    return weights


def auxiliary(initial, new_year, swdown, pred, target, divisor):
    import jax.numpy as jnp
    import optax
    from jax.experimental import checkify

    score, present = annual_support(pred.wet, pred.logit, initial)
    checkify.check(jnp.all(present == (pred.roots > 0)), "B5 predicted support mismatch")
    eligible = initial > 0
    label = (target.roots == 0).astype(score.dtype)
    support = optax.sigmoid_binary_cross_entropy(score, label)
    support = (support * eligible).sum() / (eligible.sum() * score.shape[0])

    weights = teacher_roots(initial, new_year, target)
    mask = inlet_mask(swdown, target.end.humrel)
    count = jnp.maximum(1, mask.sum())
    amount = optax.huber_loss((pred.amount - target.end.shumdiag) / 0.20)
    amount = (mask * (weights * amount).sum(axis=-1)).sum() / count
    humidity = optax.huber_loss((pred.end.qsurf - target.end.qsurf) / divisor)
    humidity = (mask * humidity).sum() / count
    return jnp.stack((support, amount, humidity))


def objective(p, norm, site, column, params, days, target, *, mode):
    import jax.numpy as jnp
    from jax.experimental import checkify

    from . import projection_fit, training_probe

    _, (daily, pred) = training_probe.unroll(p, norm, site, column, params, days, block=0)
    checkify.check(
        jnp.all(daily.carbon.valid) & jnp.all(jnp.abs(daily.carbon.balance) < training_probe.ATOL),
        "invalid daily plant or live carbon",
    )
    loss, (parts, stats) = projection_fit.original(daily, pred, target, norm)
    extra = auxiliary(site.initial_roots, days.new_year, days.air.swdown, pred, target, norm.humidity.divisor)
    original = loss
    for weight, term in zip(COEFFICIENTS[mode], extra, strict=True):
        if weight:
            loss = loss + weight * term
    summary = jnp.concatenate((stats, (daily.obs[:, 0] < 0).sum()[None], original[None]))
    return loss, (jnp.concatenate((parts, extra)), summary)
