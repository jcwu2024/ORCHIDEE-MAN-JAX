"""Weighted daily water-budget projection for the B12 15-component state."""

import jax.numpy as jnp
import numpy as np

N_NODES = 11
N_COMPONENTS = 15
BARE = 11
SATURATION = 0.41


def _shape(x, target, sigma, thickness):
    if x.shape != (N_COMPONENTS,) or target.shape != () or sigma.shape != x.shape or thickness.shape != (N_NODES,):
        raise ValueError("expected one 15-component budget, a scalar target, and 11 nodal thicknesses")


def project(x, target, sigma, thickness):
    """Project a feasible candidate onto the daily sum at minimum weighted squared distance.

    The first 11 components are nodal water amounts, then bare evaporation
    (signed), transpiration, runoff and drainage. The caller supplies positive
    finite RMS scales and nodal thicknesses. The signed residual selects a
    direction, so each component can encounter at most one bound.
    """
    x, target, sigma, thickness = (jnp.asarray(v, dtype=jnp.float64) for v in (x, target, sigma, thickness))
    _shape(x, target, sigma, thickness)
    index = jnp.arange(N_COMPONENTS)
    upper_nodes = SATURATION * thickness
    upper = jnp.concatenate((upper_nodes, jnp.zeros(N_COMPONENTS - N_NODES, x.dtype)))
    residual = target - jnp.sum(x)
    increase = residual >= 0
    direction = jnp.where(increase, 1.0, -1.0)
    amount = direction * residual
    bounded = jnp.where(increase, index < N_NODES, index != BARE)
    limit = jnp.where(increase, upper, 0.0)
    room = jnp.where(bounded, direction * (limit - x), 0.0)
    weight = jnp.square(sigma)

    # At a bounded component's breakpoint, sum the movement of all components.
    # Unbounded components have no breakpoint and contribute their full movement.
    breakpoint = room / weight
    candidates = breakpoint[:, None] * weight[None, :]
    movement = jnp.where(bounded[None, :], jnp.minimum(candidates, room[None, :]), candidates)
    at_breakpoint = jnp.sum(movement, axis=1)
    active = bounded & (at_breakpoint <= amount)

    # On the selected affine segment, solve the equality exactly. The bare
    # evaporation component is never active, hence this denominator is positive.
    # Keeping the signed residual in this expression gives the proper tangent
    # even when all components are unchanged at zero residual.
    remaining = amount - jnp.sum(jnp.where(active, room, 0.0))
    slope = jnp.sum(jnp.where(active, 0.0, weight))
    trial = x + direction * (remaining / slope) * weight
    result = jnp.where(active, limit, trial)

    # Guard against roundoff at the boundaries. Strict comparisons preserve the
    # chosen segment's derivative at an exactly attained free-side boundary.
    nodes = jnp.where(result[:N_NODES] > upper_nodes, upper_nodes, result[:N_NODES])
    nodes = jnp.where(nodes < 0, 0.0, nodes)
    outflows = jnp.where(result[BARE + 1 :] < 0, 0.0, result[BARE + 1 :])
    return jnp.concatenate((nodes, result[BARE : BARE + 1], outflows))


def project_numpy(x, target, sigma, thickness):
    """Independent scalar bisection of the monotone clipped-sum equation."""
    x, target, sigma, thickness = (np.asarray(v, dtype=np.float64) for v in (x, target, sigma, thickness))
    _shape(x, target, sigma, thickness)
    lower = np.zeros(N_COMPONENTS)
    lower[BARE] = -np.inf
    upper = np.r_[SATURATION * thickness, np.full(N_COMPONENTS - N_NODES, np.inf)]
    if (
        not all(np.isfinite(v).all() for v in (x, target, sigma, thickness))
        or np.any(sigma <= 0)
        or np.any(thickness <= 0)
        or np.any(x < lower)
        or np.any(x > upper)
    ):
        raise ValueError("expected finite feasible candidates and positive scales and thicknesses")

    residual = float(target - x.sum())
    if residual == 0:
        return x.copy()
    weight = np.square(sigma)
    # A signed shift carried solely by bare evaporation already spans the
    # residual. Other components move monotonically in the same direction.
    endpoint = residual / weight[BARE]
    lo, hi = min(0.0, endpoint), max(0.0, endpoint)

    def mismatch(lam):
        # Work in increments for the reference root find to avoid cancellation
        # from summing a large pre-existing water inventory each iteration.
        return float(np.clip(lam * weight, lower - x, upper - x).sum() - residual)

    for _ in range(256):
        mid = lo + (hi - lo) * 0.5
        if mid == lo or mid == hi:
            break
        diff = mismatch(mid)
        if diff == 0.0:
            lo = hi = mid
            break
        if diff < 0:
            lo = mid
        else:
            hi = mid
    lam = min((lo, hi), key=lambda v: abs(mismatch(v)))
    return np.clip(x + lam * weight, lower, upper)
