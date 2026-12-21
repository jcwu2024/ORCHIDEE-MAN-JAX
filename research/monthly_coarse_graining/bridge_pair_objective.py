"""B10 carbon errors and exact, memory-bounded paired adjoint."""

from functools import partial
from pathlib import Path

import numpy as np

from . import shared_score as score
from .delivery_capture import verify

PLAN = Path(__file__).with_name("BRIDGE_PAIR_PROTOCOL.md")
PLAN_SHA = "454f46e4dea451d60706d7f0dbc017c7e04f98f51606d375780b36b4a15e4793"
ARMS = ("base", "vc90", "vc110", "slow_minus", "slow_plus")
COEFFICIENTS = {"grouped": (0, 0), "base": (1, 0), "response": (0, 1), "joint": (1, 1)}
RATE, SMOOTH = 0.0001, 0.01
EPOCHS = 4
N = len(ARMS)
STARTS = np.r_[0, np.flatnonzero(np.diff(score.MONTH)) + 1]
LENGTHS = np.bincount(score.MONTH)


def schedule(years, seed):
    sites = sorted(years)
    rng = np.random.Generator(np.random.PCG64(seed + 30000))
    return [
        (epoch, [(sites[int(i)], arm) for arm in ARMS])
        for epoch in range(1, EPOCHS + 1)
        for i in rng.permutation(len(sites))
    ]


def periods(obs):
    """Match shared_score.periods in no-leap years, including the stock clock."""
    import jax.numpy as jnp

    verify(obs.ndim == 2 and obs.shape[1] == len(score.OBS) and len(obs) and len(obs) % 365 == 0, "calendar")
    years = obs.reshape(-1, 365, len(score.OBS))
    means = jnp.stack([years[:, i : i + n].mean(axis=1) for i, n in zip(STARTS, LENGTHS, strict=True)], axis=1)
    return tuple(years[:, -1, j] if j in score.STOCK else means[:, :, j].ravel() for j in range(len(score.OBS)))


def pair(obs, target, ref, truth, base):
    """Return a smoothed B or one arm of D plus the unsmoothed errors.

    ref is an independent argument here. Its cotangent must be applied to
    the recomputed base trajectory. Both targets are fixed physical series.
    """
    import jax.numpy as jnp

    verify(obs.shape == target.shape == truth.shape == ref.shape, "unpaired observation lengths")
    ref_periods = periods(truth)
    scales = jnp.maximum(jnp.stack([jnp.sqrt(jnp.mean(x * x)) for x in ref_periods]), jnp.asarray(score.FLOOR))
    actual, delta = [], []
    for j, (x, y, x0, y0) in enumerate(zip(periods(obs), periods(target), periods(ref), ref_periods, strict=True)):
        error = (x - y) / scales[j]
        actual.append(jnp.mean(error**2))
        delta.append(jnp.mean((error - (x0 - y0) / scales[j]) ** 2))
    a2 = jnp.stack(actual)
    e2 = jnp.where(base, a2, jnp.stack(delta))
    smooth = jnp.sqrt(e2 + SMOOTH**2) - SMOOTH
    # Exact RMS is diagnostic only, including zero residuals.
    return smooth.mean(), (jnp.sqrt(a2), jnp.sqrt(e2), scales)


def objective(p, norm, site, column, params, days, target, ref, truth, adjoint, base, coeff):
    """One of five gradients. Combine them in protocol order before clipping."""
    import jax.numpy as jnp
    from jax.experimental import checkify

    from . import projection_fit, training_probe

    _, (daily, pred) = training_probe.unroll(p, norm, site, column, params, days, block=0)
    checkify.check(
        jnp.all(daily.carbon.valid) & jnp.all(jnp.abs(daily.carbon.balance) < training_probe.ATOL),
        "invalid daily plant or live carbon",
    )
    original, (parts, stats) = projection_fit.original(daily, pred, target, norm)
    stats = jnp.concatenate((stats, (daily.obs[:, 0] < 0).sum()[None]))
    term, diagnostics = pair(daily.obs, target.obs, ref, truth, base)
    # Differentiate the unscaled original term. Dividing by five only at
    # the end keeps the zero-weight control identical to each old gradient.
    # The adjoint term contributes to a derivative, never to reported loss.
    extra = jnp.where(base, N * coeff[0] * term + jnp.vdot(daily.obs, adjoint), (N / (N - 1)) * coeff[1] * term)
    return original + extra, (daily.obs, original, parts, stats, term, diagnostics)


def kernels():
    import jax

    from . import checked_fit, training_probe

    grad = jax.value_and_grad(checked_fit.preserve_checks(objective), argnums=(0, 7), has_aux=True)
    return partial(training_probe.forward, block=0), grad


def average(gradients):
    """All gradients use the same parameters. The base includes sum(ref VJPs)."""
    import jax

    verify(len(gradients) == N, "complete station required")
    return jax.tree.map(lambda *gs: sum(gs) / N, *gradients)


def metrics(examples, mode):
    """Station objective, excluding the adjoint carrier, plus comparable scores."""
    coeff = COEFFICIENTS[mode]
    verify(len(examples) == N, "five carbon trajectories")
    original, b, d, raw, effect = [], [], [], [], []
    for i, row in enumerate(examples):
        a = np.asarray(row["trajectory"])
        e = np.asarray(row["error"])
        verify(
            a.shape == e.shape == (6,)
            and (e >= 0).all()
            and (a >= 0).all()
            and np.isfinite(a).all()
            and np.isfinite(e).all(),
            "B10 carbon error",
        )
        smooth = np.mean(np.sqrt(e**2 + SMOOTH**2) - SMOOTH)
        verify(np.isclose(row["term"], smooth, atol=1e-12, rtol=1e-12), "B10 smooth score")
        if i == 0:
            np.testing.assert_allclose(a, e, atol=1e-12, rtol=1e-12)
        (b if i == 0 else d).append(row["term"])
        original.append(row["loss"])
        raw.append(a)
        if i:
            effect.append(e)
    original = float(np.mean(original))
    return dict(
        loss=original + coeff[0] * b[0] + coeff[1] * float(np.mean(d)),
        original=original,
        smooth_B=b[0],
        smooth_D=float(np.mean(d)),
        A=float(np.mean(raw)),
        B=float(np.mean(raw[0])),
        D=float(np.mean(effect)),
    )
