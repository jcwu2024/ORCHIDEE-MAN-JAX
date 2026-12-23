"""Retain only the invariant forcing code between calls with distinct ecological parameters."""

from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax.experimental import checkify

from . import daily_inverse, large_model, large_speed
from .checked_fit import preserve_checks


class Times(NamedTuple):
    end_clock: object


class Frozen(NamedTuple):
    origin: object
    first: object
    subsequent: object
    weights: object
    norm: object


def prepare(case, p, norm):
    """Build once for a fixed cold case and fixed network. Checkify before use."""
    n = len(case.days.end_clock)
    if n < 365 or n % 365 or case.params.shape != (4,) or case.seed is None:
        raise ValueError("expected a complete cold case")
    days = case.days
    checkify.check(
        (case.column.clock == 0)
        & jnp.all(days.end_clock == 48 * jnp.arange(1, n + 1))
        & jnp.all(days.new_year == (jnp.arange(n) % 365 == 0)),
        "source clock or annual boundary",
    )
    # Encoding is local to a single day. Scan years to bound the temporary work space.
    blocks = jax.tree.map(lambda x: x.reshape((-1, 365, *x.shape[1:])), days)
    encoded = jax.lax.map(lambda b: large_model.encode(p, norm, b), blocks)
    rest = jax.tree.map(lambda x: x.reshape((n, *x.shape[2:]))[1:], encoded)
    checkify.check(
        jnp.all(jnp.isfinite(rest.code.rows)) & jnp.all(jnp.isfinite(rest.code.summary)), "weather encoder nonfinite"
    )
    first = jax.tree.map(lambda x: x[0], days)
    return Frozen(case._replace(days=Times(days.end_clock)), first, rest, p, norm)


def trajectory(q, prepared, *, signed=True):
    """Vary only the four physical multipliers. The returned state is never fed to a later call."""
    if q.shape != (4,):
        raise ValueError("expected four ecological parameter multipliers")
    case, first, rest, p, norm = prepared
    params = case.params * q
    state, one, _ = large_model.hybrid_first(case.site, case.column, params, case.seed, first, p, norm)
    end, later = large_model.scan(case.site, state, params, rest, p, norm, signed=signed, remat=True)
    daily = jax.tree.map(lambda a, b: jnp.concatenate((a[None], b)), one, later)
    large_speed._check_trajectory(case, end, daily)
    return end, daily


def _scalar(q, prepared, cotangent):
    _, daily = trajectory(q, prepared)
    return jnp.vdot(cotangent, daily_inverse.observe(daily.obs))


def value_and_grad(q, prepared, cotangent):
    """Only the multiplier derivatives are meaningful with a frozen code."""
    return jax.value_and_grad(preserve_checks(_scalar))(q, prepared, cotangent)
