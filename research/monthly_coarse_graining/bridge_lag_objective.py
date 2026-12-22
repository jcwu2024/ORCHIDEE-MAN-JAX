"""B17: B10 joint loss with a different autonomous rollout. Pair both trajectories in reverse."""

from functools import partial

from . import bridge_pair_objective as obj


def forward(p, norm, site, column, params, days, *, feedback):
    from . import bridge_lag

    end, daily = bridge_lag.integrate(site, column, params, days, p, norm, feedback)
    return daily.obs, end


def objective(p, norm, site, column, params, days, target, ref, truth, adjoint, base, coeff, *, feedback):
    """One of five gradients. Combine them in protocol order before clipping."""
    import jax.numpy as jnp
    from jax.experimental import checkify

    from . import bridge_lag, projection_fit, training_probe

    _, (daily, pred, _) = bridge_lag.integrate(site, column, params, days, p, norm, feedback, trace=True, remat=True)
    checkify.check(
        jnp.all(daily.carbon.valid) & jnp.all(jnp.abs(daily.carbon.balance) < training_probe.ATOL),
        "invalid daily plant or live carbon",
    )
    original, (parts, stats) = projection_fit.original(daily, pred, target, norm)
    stats = jnp.concatenate((stats, (daily.obs[:, 0] < 0).sum()[None]))
    term, diagnostics = obj.pair(daily.obs, target.obs, ref, truth, base)
    # Differentiate the unscaled original term. Dividing by five only at
    # the end keeps the zero-weight control identical to each old gradient.
    # The adjoint term contributes to a derivative, never to reported loss.
    extra = jnp.where(
        base, obj.N * coeff[0] * term + jnp.vdot(daily.obs, adjoint), (obj.N / (obj.N - 1)) * coeff[1] * term
    )
    return original + extra, (daily.obs, original, parts, stats, term, diagnostics)


def kernels(mode):
    import jax

    from . import bridge_lag, checked_fit

    if mode not in bridge_lag.MODES:
        raise ValueError("B17 requires a registered feedback mode")
    use = mode == "canopy"
    value = partial(objective, feedback=use)
    grad = jax.value_and_grad(checked_fit.preserve_checks(value), argnums=(0, 7), has_aux=True)
    return partial(forward, feedback=use), grad
