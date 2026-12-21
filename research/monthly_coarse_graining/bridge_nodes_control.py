"""B13b matched inputs, annual root replays and a short differentiable state transfer."""

import jax
import jax.numpy as jnp
import numpy as np

from . import bridge_nodes as b
from . import bridge_soil_eval as e
from .delivery_capture import verify

ATOL = 1e-8


def compare(x, y, key):
    a = np.asarray(x)
    c = np.asarray(y)
    np.testing.assert_allclose(a, c, atol=ATOL, rtol=0.0)
    if key in ("h", "growth", "roots", "profile", "direct", "mc"):
        threshold = {"h": 1e-8, "mc": b.day.WILT}.get(key, 0.0)
        np.testing.assert_array_equal(a > threshold, c > threshold)
    return float(np.max(abs(a - c)))


def validate(p, parent, norm, dz, soil, nodes, order):
    old, teacher = b.roll.extract(soil, order, 20)
    x, target = b.extract(soil, nodes, order, 20)
    np.testing.assert_allclose(target.nodes[..., -1, :], teacher.mc, atol=ATOL, rtol=0.0)
    for orig, new in zip(teacher, target.water, strict=True):
        np.testing.assert_array_equal(orig, new)
    code = b.net.encode(p, norm, x.weather)
    # Hold all inputs fixed: the first split day is the unmodified B8 diagnostic.
    baseline = jax.device_get(jax.jit(b.roll.predict)(parent, norm, old, False))
    predict = jax.jit(b.predict)
    a = jax.device_get(predict(p, norm, dz, x, False))
    c = jax.device_get(predict(p, norm, dz, x, True))
    same = {
        k: compare(getattr(baseline, k)[0], getattr(a, "direct" if k == "profile" else k)[0], k)
        for k in ("roots", "h", "growth", "profile", "wet", "amount", "gate")
    }
    first = {
        k: compare(getattr(a, k)[0], getattr(c, k)[0], k)
        for k in ("mc", "profile", "direct", "wet", "amount", "node_wet", "amplitude")
    }
    state = jax.tree.map(lambda v: v[0, 0], x.initial)
    branches = {}
    for mode, out in (("split", a), ("linked", c)):
        s = state
        diffs = {}
        for day in range(2):
            y = jax.tree.map(lambda v: v[day, 0], code)
            s, one = jax.jit(b.decode)(p, dz, y, x.plant[day, 0, 0], s, x.reset[0], mode == "linked")
            for k, value in one._asdict().items():
                d = compare(value, getattr(out, k)[day, 0, 0], k)
                diffs[k] = max(diffs.get(k, 0.0), d)
            np.testing.assert_array_equal(s.h, one.h[-1])
            np.testing.assert_array_equal(s.mc, one.mc[-1])
        branches[mode] = diffs
    return dict(previous=same, first=first, carried=branches, h_difference=float(abs(a.h[0] - c.h[0]).max()))


def clock(p, norm, dz, x, length):
    flags = x.plant[..., -1]
    verify(len(flags) == length and np.isin(flags, (0, 1)).all(), "B13b calendar")
    if length >= 365:
        np.testing.assert_array_equal(
            flags, np.broadcast_to((np.arange(length) % 365 == 0)[:, None, None], flags.shape)
        )
    record = dict(resets=int(flags.sum()), roots={})
    fn = jax.jit(b.predict)
    for mode in b.MODES:
        out = jax.device_get(fn(p, norm, dz, x, mode == "linked"))
        profile = out.profile if mode == "linked" else out.direct
        maxima = {}
        for i in range(flags.shape[1]):
            for arm in range(flags.shape[2]):
                key = (slice(None), i, arm)
                entering = np.vstack((x.initial.roots[i, arm], out.roots[key][:-1]))
                entering[flags[key] > 0] = x.reset[i]
                np.testing.assert_array_equal(entering[0], x.initial.roots[i, arm])
                for k, value in zip(("roots", "h", "growth"), e.root_replay(entering, profile[key]), strict=True):
                    d = compare(getattr(out, k)[key], value, k)
                    maxima[k] = max(maxima.get(k, 0.0), d)
        record["roots"][mode] = maxima
        del profile, out
    return record


def gradient(p, norm, dz, x):
    """Only day one's node head is perturbed. Test the water carried to day three."""
    code = b.net.encode(p, norm, x.weather[:3, 0])
    initial = jax.tree.map(lambda v: jnp.asarray(v[0, 0]), x.initial)
    w, bias = p["nodes"]

    def objective(delta):
        state = initial
        first = dict(p, nodes=(w, jnp.asarray(bias).at[:11].add(delta)))
        flags = []
        for i in range(3):
            state, q = b.decode(
                first if i == 0 else p,
                dz,
                jax.tree.map(lambda v: v[i], code),
                x.plant[i, 0, 0],
                state,
                x.reset[0],
                True,
            )
            flags.extend((q.node_wet > 0, q.profile > 0, q.profile >= 0.8, q.roots > 0, q.h > 1e-8))
        return state.mc.sum(), tuple(flags)

    fun = jax.jit(objective)
    _, flags = fun(0.0)

    def scalar(z):
        return objective(z)[0]

    rev = float(jax.jit(jax.grad(scalar))(0.0))
    fwd = float(jax.jit(jax.jacfwd(scalar))(0.0))
    np.testing.assert_allclose(fwd, rev, rtol=1e-8, atol=1e-10)
    verify(np.isfinite(rev), "B13b nonfinite node derivative")
    rows = []
    for eps in (1e-5, 1e-6):
        plus, pf = fun(eps)
        minus, mf = fun(-eps)
        changed = sum(
            int(np.count_nonzero(np.asarray(a) != np.asarray(c)))
            for m in (pf, mf)
            for a, c in zip(m, flags, strict=True)
        )
        fd = float((plus - minus) / (2 * eps))
        rows.append(dict(step=eps, fd=fd, abs_error=abs(fd - rev), changed=changed))
        if not changed:
            np.testing.assert_allclose(fd, rev, rtol=1e-5, atol=2e-7)
    verify(any(not row["changed"] for row in rows), "no same-branch finite difference")
    return dict(ad=rev, jvp=fwd, differences=rows)
