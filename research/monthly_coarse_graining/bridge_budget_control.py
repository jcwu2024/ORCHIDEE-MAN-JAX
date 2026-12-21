"""Real-window controls for B12, without updating the selected initialization."""

import jax
import jax.numpy as jnp
import numpy as np

from . import bridge_budget as b
from . import bridge_soil_eval as ev
from .delivery_capture import verify

ATOL = 1.0e-8


def compare(x, y):
    a = np.asarray(x)
    v = np.asarray(y)
    verify(a.shape == v.shape and a.dtype == v.dtype, "B12 control shape")
    d = float(abs(a - v).max())
    verify(d <= ATOL, ("B12 control tolerance", d))
    return d


def annual(out, old, x):
    """Recompute all root updates for these five-arm pilot samples in NumPy."""
    a = out.water
    diffs = {}
    for i in range(a.h.shape[1]):
        for arm in range(a.h.shape[2]):
            idx = (slice(None), i, arm)
            roots = a.roots[idx]
            entering = np.concatenate((old.roots[i, arm][None], roots[:-1]))
            annual = x.plant[idx][..., -1] > 0
            entering[annual] = x.reset[i]
            np.testing.assert_array_equal(entering[0], old.roots[i, arm])
            for k, q in zip(("roots", "h", "growth"), ev.root_replay(entering, a.profile[idx]), strict=True):
                v = getattr(a, k)[idx]
                d = compare(v, q)
                threshold = 1.0e-8 if k == "h" else 0.0
                np.testing.assert_array_equal(v > threshold, q > threshold)
                diffs[k] = max(diffs.get(k, 0.0), d)
    return diffs


def conservation(x, out, s):
    v = out.water
    flux = out.ledger
    prev = np.concatenate((x.initial.mc[None], v.mc[:-1]))
    old_store = np.concatenate((x.initial.store[None], flux[:-1, ..., 0]))
    balance = (v.mc - prev) @ s.thickness + flux.sum(-1) - old_store - x.rain[..., None]
    maximum = compare(balance, -out.residual)
    verify(
        float(abs(balance).max()) <= ATOL
        and v.mc.min() >= 0
        and v.mc.max() <= 0.41 + 1.0e-12
        and flux[..., 3:].min() >= 0
        and out.ground.min() >= -1.0e-12,
        "B12 day bounds or closure",
    )
    sigma = np.r_[s.node_change, s.rms[2:]]
    target = prev @ s.thickness + out.ground
    raw = np.concatenate((out.raw_mc * s.thickness, out.raw_ledger[..., 2:]), axis=-1)
    actual = np.concatenate((v.mc * s.thickness, flux[..., 2:]), axis=-1)
    reference = 0.0
    n = target.size
    indices = np.unique(
        np.r_[np.linspace(0, n - 1, 25, dtype=np.int32), out.imbalance.argmin(), out.imbalance.argmax()]
    )
    for i in indices:
        address = np.unravel_index(i, target.shape)
        baseline = b.projection.project_numpy(raw[address], target[address], sigma, s.thickness)
        reference = max(reference, compare(baseline, actual[address]))
    return dict(reference_max=reference, checks=len(indices), budget=float(abs(balance).max()), reported=maximum)


def validate(p, parent, norm, scale, soil, water, order):
    old, truth = b.roll.extract(soil, order, 20)
    x, target = b.extract(soil, water, order, 20)
    for a, q in zip(truth, target.water, strict=True):
        np.testing.assert_array_equal(a, q)
    original = jax.device_get(jax.jit(b.roll.predict)(parent, norm, old, False))
    predict = jax.jit(b.predict)
    raw = jax.device_get(predict(p, norm, scale, x, False))
    same = {k: compare(v, getattr(raw.water, k)) for k, v in original._asdict().items()}
    for k in ("roots", "h", "growth", "profile"):
        threshold = 1.0e-8 if k == "h" else 0.0
        np.testing.assert_array_equal(getattr(original, k) > threshold, getattr(raw.water, k) > threshold)
    fixed = jax.device_get(predict(p, norm, scale, x, True))
    initial = {
        k: compare(getattr(raw.water, k)[0], getattr(fixed.water, k)[0]) for k in ("h", "growth", "profile", "roots")
    }
    changed = float(abs(raw.water.mc - fixed.water.mc).max())
    verify(changed > 1.0e-10, "empty B12 projection control")
    check = conservation(x, fixed, scale)
    return dict(
        previous=same,
        first=initial,
        mc_difference=changed,
        balance=check,
        roots={k: annual(v, x.initial, x) for k, v in (("open", raw), ("closed", fixed))},
    )


def clock(p, norm, scale, x, length):
    """Replay each window, including all annual resets, from that window's entry."""
    np.testing.assert_allclose(np.expm1(x.weather[..., 7]).sum(-1), x.rain, rtol=0, atol=ATOL)
    flags = x.plant[..., -1]
    verify(len(flags) == length and np.isin(flags, (0, 1)).all(), "clock in B12")
    if length >= 365:
        expected = np.arange(length) % 365 == 0
        np.testing.assert_array_equal(flags, np.broadcast_to(expected[:, None, None], flags.shape))
    fixed = jax.device_get(jax.jit(b.predict)(p, norm, scale, x, True))
    return dict(resets=int(flags.sum()), roots=annual(fixed, x.initial, x), balance=conservation(x, fixed, scale))


def gradient(p, norm, scale, x):
    """A signed derivative through the budget and the subsequent day's storage."""

    def few(v):
        return jnp.asarray(v[:3, :1, :1])

    small = b.Inputs(
        x.weather[:3, :1], few(x.plant), x.rain[:3, :1], x.reset[:1], jax.tree.map(lambda v: v[:1, :1], x.initial)
    )
    p = jax.tree.map(jnp.asarray, p)

    def fn(delta):
        weight, bias = p["flux"]
        weights = dict(p, flux=(weight, bias.at[-1].add(delta)))
        q = b.predict(weights, norm, scale, small, True)
        return q.water.mc[-1, 0, 0] @ scale.thickness

    compiled = jax.jit(fn)
    derivative = float(jax.jit(jax.grad(fn))(0.0))
    verify(np.isfinite(derivative) and abs(derivative) > 1.0e-12, "no B12 cumulative derivative")
    rows = []
    for step in (1.0e-5, 1.0e-6):
        fd = float((compiled(step) - compiled(-step)) / (2 * step))
        rows.append(dict(step=step, fd=fd, abs_error=abs(fd - derivative)))
        np.testing.assert_allclose(fd, derivative, rtol=1.0e-5, atol=2.0e-7)
    return dict(ad=derivative, differences=rows)
