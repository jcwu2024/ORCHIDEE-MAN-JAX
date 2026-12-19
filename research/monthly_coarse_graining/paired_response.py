"""Intervention loss for a shared daily canopy model.

Within each pair the meteorology and initial state are identical. The two
prognostic trajectories are independent. The probability channel is used
only for supervised training. Actual C3 retains the hard, shifted inlet.
"""

import numpy as np

from . import daily_fit as fit
from . import daily_joint as joint
from .shared_score import FLOOR

RESPONSE = ("monthly_change", "end_stock_change", "supply_change", "gate_change")
STATS = (
    "actual_base",
    "actual_shift",
    "teacher_base",
    "teacher_shift",
    "zero_base",
    "zero_shift",
    "teacher_zero_base",
    "teacher_zero_shift",
    "max_live_residual",
)


def carbon_change(obs, truth):
    """Match interventional *differences* in physical units normalized within a station."""
    import jax
    import jax.numpy as jnp
    from optax import huber_loss

    if obs.shape != truth.shape or obs.shape[0] != 2 or obs.shape[2] != 6 or obs.shape[1] % 365:
        raise ValueError("two complete trajectories required")
    error = (obs[1] - obs[0]) - (truth[1] - truth[0])
    block = jnp.stack((truth[0], error))
    columns = jnp.array([0, 1, 4, 5])
    flux = block[:, :, columns].reshape((-1, 365, 4))
    months = jax.vmap(
        lambda v: jax.ops.segment_sum(v, jnp.asarray(joint.MONTH), num_segments=12, indices_are_sorted=True)
    )(flux)
    months = (months / jnp.asarray(np.bincount(joint.MONTH))[:, None]).reshape((2, -1, 4))
    end = block[:, 364::365, 2:4]

    def loss(base, diff, floor):
        scale = jnp.maximum(jnp.sqrt(jnp.mean(base**2, axis=0)), floor)
        return huber_loss(diff / (0.05 * scale)).mean()

    floors = jnp.asarray(FLOOR)
    return jnp.stack((loss(*months, floors[columns]), loss(*end, floors[2:4])))


def water_change(logit, amount, supply):
    """Daily fraction of supplied intervals and mean supply, training supervision only."""
    import jax
    import jax.numpy as jnp
    from optax import huber_loss

    prob = jax.nn.sigmoid(logit)

    def change(x):
        day = x.mean(-1)
        return day[1] - day[0]

    def paired(x, y):
        return huber_loss((change(x) - change(y)) / 0.10).mean()

    return jnp.stack((paired(prob * amount, supply), paired(prob, (supply > 1e-8).astype(amount.dtype))))


def objective(p, norm, site, state, days, arms, weight, emphasis):
    import jax
    import jax.numpy as jnp

    from . import daily_reduced as model

    def one(row):
        params, arjv, target = row
        slot = site._replace(arjv=arjv)
        _, (d, pred, _) = model.integrate(slot, state, params, days, p, norm, trace=True, remat=True)
        main = joint.carbon_terms(d.obs, target.obs)
        aux = fit.loss_terms(pred, target.end, norm, target.moisture, target.roots)
        return main, aux, d.obs, pred.logit, pred.amount, jnp.max(jnp.abs(d.carbon.balance))

    main, aux, obs, logits, amount, closure = jax.lax.map(one, arms)
    target = arms[2]
    response = jnp.concatenate((carbon_change(obs, target.obs), water_change(logits, amount, target.end.humrel)))
    loss = main.mean() + emphasis * aux.mean() + weight * response.mean()
    terms = jnp.concatenate((main.mean(0), aux.mean(0), response))
    stats = jnp.concatenate(
        (
            obs[:, :, 0].sum(1),
            target.obs[:, :, 0].sum(1),
            (obs[:, :, 0] == 0).sum(1),
            (target.obs[:, :, 0] == 0).sum(1),
            closure.max()[None],
        )
    )
    return loss, (terms, stats)
