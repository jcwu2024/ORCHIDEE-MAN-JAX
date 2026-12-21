"""B9 controls on actual canopy, restart, boundary and first-four-year batches."""

import jax
import jax.numpy as jnp
import numpy as np

from . import bridge_soil_day as day
from . import bridge_soil_roll as roll
from .delivery_capture import verify


def compare(left, right):
    error, n = 0.0, 0
    for name, x, y in zip(day.Prediction._fields, left, right, strict=True):
        a, b = np.asarray(x), np.asarray(y)
        verify(a.shape == b.shape and np.isfinite(a).all() and np.isfinite(b).all(), ("control", name))
        diff = np.max(abs(a - b))
        verify(diff <= 1e-10, ("same inputs", name, diff))
        if name in ("roots", "h", "profile", "wet", "gate", "growth"):
            threshold = 1e-8 if name == "h" else 0.0
            np.testing.assert_array_equal(a > threshold, b > threshold)
        n += a.size
        error = max(error, float(diff))
    return dict(max_error=error, elements=n)


def derivative(p, norm, x):
    """Isolate propagation over midnight, independently of direct same-day losses."""
    probe = roll.Inputs(x.weather[:2, :1], x.plant[:2, :1], jax.tree.map(lambda a: a[:2, :1], x.truth), x.reset[:1])
    probe = jax.tree.map(jnp.asarray, probe)

    def terminal(offset, daily):
        mc = probe.truth.mc.at[0, 0, 0, 10].add(offset)
        changed = probe._replace(truth=probe.truth._replace(mc=mc))
        return roll.predict(p, norm, changed, daily).z[1, 0, :, 10]

    f = jax.jit(terminal)
    ad = jax.jit(jax.jacrev(terminal))
    truth = ad(0.0, True)
    grad = ad(0.0, False)
    np.testing.assert_array_equal(truth, 0.0)
    np.testing.assert_array_equal(grad[1:], 0.0)
    verify(np.isfinite(grad).all() and abs(grad[0]) > 1e-7, "inactive cross-day storage derivative")
    checks = []
    for h in (1e-7, 1e-8):
        fd = (f(h, False) - f(-h, False)) / (2 * h)
        np.testing.assert_allclose(grad, fd, rtol=1e-5, atol=1e-7)
        checks.append(dict(step=h, derivative=float(fd[0]), max_error=float(np.max(abs(grad - fd)))))
    return dict(cross_day=float(grad[0]), finite_differences=checks, no_other_arm=True, daily_zero=True)


def verify_inputs(p, norm, arrays):
    # First 20 days, plus a 20-day window beginning five days before the second year.
    windows = np.array([0, 18])
    x, y = roll.extract(arrays, windows, 20)
    predict = jax.jit(roll.predict)
    teacher = predict(p, norm, x, True)
    free = predict(p, norm, x, False)
    flat, target = day.extract(arrays, roll.indices(windows, 20).reshape(-1))
    ref = jax.jit(day.predict)(p, norm, flat, True)
    direct = compare(ref, jax.tree.map(lambda v: v.reshape((-1, *v.shape[3:])), teacher))
    np.testing.assert_allclose(day.losses(ref, target), day.losses(teacher, y), rtol=1e-10, atol=1e-11)
    first = compare(jax.tree.map(lambda a: a[0], teacher), jax.tree.map(lambda a: a[0], free))
    poisoned = jax.tree.map(lambda a: np.concatenate((a[:1], np.zeros_like(a[1:]))), x.truth)
    no_feedback = predict(p, norm, x._replace(truth=poisoned), False)
    jax.tree.map(np.testing.assert_array_equal, free, no_feedback)
    verify(x.plant[5, 1, :, -1].all() and not x.plant[4, 1, :, -1].any(), "annual crossing")
    boundary = day.Dawn(
        np.repeat(x.weather[5, 1, None], 5, axis=0),
        x.plant[5, 1],
        free.mc[4, 1],
        np.broadcast_to(x.reset[1], (5, 11)),
        free.h[4, 1, :, -1],
    )
    crossing = compare(jax.jit(day.predict)(p, norm, boundary, True), jax.tree.map(lambda a: a[5, 1], free))
    return dict(single_day=direct, first=first, annual=crossing, shielded=True, derivative=derivative(p, norm, x))
