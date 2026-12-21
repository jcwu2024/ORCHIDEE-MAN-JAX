"""Small independent B11 checks before any trainable correction run."""

import jax
import jax.numpy as jnp
import numpy as np

from . import bridge_conductance as b
from .delivery_capture import verify


def delta(x, y):
    a, c = np.asarray(x), np.asarray(y)
    verify(a.shape == c.shape and np.isfinite(a).all() and np.isfinite(c).all(), "B11 comparison shape")
    gap = float(np.max(np.abs(a - c), initial=0.0))
    verify(gap <= 1e-8, ("B11 mismatch", gap))
    return gap


def first_pass(x):
    """Bypass the humidity correction and inject zero changes to both profile outputs."""

    def step(roots, row):
        annual, first = row
        entering = jnp.where(annual[:, None] > 0, x.reset, roots)
        v = jax.vmap(b.correct, in_axes=(0, None, 0))(first, jnp.zeros((48, 24)), entering)
        return v.roots, (v.h, v.growth, v.profile, v.roots)

    _, fields = jax.lax.scan(step, jnp.broadcast_to(x.reset, (5, 11)), (x.plant[..., -1], x.first))
    h, g, profile, roots = fields
    ref = jnp.where(x.first.wet > 0, x.first.amount, 0.0)
    mismatch = (
        jnp.sum((h > 1e-8) != (x.first.h > 1e-8))
        + jnp.sum((g > 0) != (x.first.growth > 0))
        + jnp.sum((profile > 0) != (ref > 0))
        + jnp.sum(jnp.abs(roots.sum(-1) - 1) > 1e-10)
    )
    return jnp.array(
        [jnp.max(jnp.abs(a - c)) for a, c in ((h, x.first.h), (g, x.first.growth), (profile, ref))]
    ), mismatch


def independent_terms(v, y):
    def huber(x):
        z = np.abs(x)
        return np.mean(np.where(z < 1, z * z / 2, z - 0.5))

    vals = []
    for f, scale in (("h", 0.2), ("profile", 0.2), ("dq", 1.0), ("transpir", 0.1)):
        err = np.asarray(getattr(v, f)) - np.asarray(getattr(y, f))
        vals.append(huber((err[:, 1:] - err[:, :1]) / scale))
    return vals


def numerical(function):
    cost = jax.jit(function)
    ad = float(jax.jit(jax.grad(function))(0.0))
    verify(np.isfinite(ad), "nonfinite B11 derivative")
    errors = []
    for eps in (1e-5, 1e-6):
        fd = float((cost(eps) - cost(-eps)) / (2 * eps))
        errors.append(dict(epsilon=eps, fd=fd, abs_error=abs(ad - fd)))
        np.testing.assert_allclose(fd, ad, atol=1.0e-7, rtol=1.0e-5)
    return dict(ad=ad, checks=errors)


def controls(p, norm, x, y):
    verify(x.plant.shape == (365, 5, 8), "one year of real five-arm controls")
    diff, miss = jax.jit(first_pass)(x)
    verify(np.isfinite(diff).all() and np.max(diff) <= 1e-8 and int(miss) == 0, "unmodified M48 control")
    v = jax.jit(b.predict)(p, norm, x, True)
    _, extra, miss = jax.jit(b.losses)(v, y, x.reset)
    verify(int(miss) == 0, "incorrect annual support")
    comparison = delta(extra, independent_terms(v, y))
    small = b.Inputs(x.weather[:3], x.plant[:3], jax.tree.map(lambda a: a[:3], x.first), x.reset)
    small = jax.tree.map(jnp.asarray, small)

    def changed(z):
        return small._replace(first=small.first._replace(gs=small.first.gs.at[0, 0].add(z)))

    fn = jax.jit(b.predict)
    original = fn(p, norm, small, True)
    shock = fn(p, norm, changed(1.0), True)
    masked = fn(p, norm, small, False)
    jax.tree.map(np.testing.assert_array_equal, masked, fn(p, norm, changed(1.0), False))
    for a, c in zip(original, shock, strict=True):
        np.testing.assert_array_equal(a[:, 1:], c[:, 1:])

    # A new year forgets any previous corrected root state, preserving memory.
    def single(old_roots):
        return b.step(
            p,
            norm,
            x.reset,
            b.State(jnp.ones(b.HIDDEN), old_roots),
            small.weather[0],
            small.plant[0, 0],
            jax.tree.map(lambda a: a[0, 0], small.first),
            True,
        )

    jax.tree.map(np.testing.assert_array_equal, single(x.reset), single(jnp.zeros_like(x.reset)))

    def lag(z):
        return b.predict(p, norm, changed(z), True).dq[1, 0].mean()

    wet = small.first

    def profile():
        old = b.State(jnp.zeros(b.HIDDEN), x.reset)
        new, ans = b.step(
            p, norm, x.reset, old, small.weather[0], small.plant[0, 0], jax.tree.map(lambda a: a[0, 0], wet), True
        )
        return new, ans

    def qterm(z):
        w, offset = p["out"]
        params = dict(p, out=(w, jnp.asarray(offset).at[-2].add(z)))
        return b.predict(params, norm, small, True).dq.mean()

    lagged = numerical(lag)
    qbias = numerical(qterm)
    verify(abs(lagged["ad"]) > 1e-12 and qbias["ad"] > 0, "inactive correction gradient")
    _, single_day = profile()
    single_gap = max(delta(u, c[0, 0]) for u, c in zip(single_day, original, strict=True))
    return dict(
        first_profile_max=diff.tolist(),
        discrete=0,
        changes=comparison,
        masked_invariant=True,
        no_cross_arm=True,
        reset=True,
        one_arm_max=single_gap,
        cross_day=lagged,
        humidity_output=qbias,
    )
