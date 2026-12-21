"""B14b control: reproduce the parent, then audit day, year and uptake boundaries."""

import jax
import jax.numpy as jnp
import numpy as np

from . import bridge_flux as b
from . import bridge_nodes_control as previous
from .delivery_capture import verify

ATOL = previous.ATOL


def difference(a, before, name):
    x = np.asarray(a)
    y = np.asarray(before)
    check = previous.compare(x, y, name)
    if name in ("mc", "profile", "wet", "gate", "node_wet", "growth", "h"):
        np.testing.assert_array_equal(x > 0.0, y > 0.0)
    if name == "mc":
        np.testing.assert_array_equal(x < b.day.WILT, y < b.day.WILT)
    if name == "profile":
        np.testing.assert_array_equal(x >= b.root_replay.PCENT, y >= b.root_replay.PCENT)
        np.testing.assert_array_equal(x == 1.0, y == 1.0)
    return check


def validate(p, parent, norm, dz, soil, nodes, labels, order):
    old, target = b.parent.extract(soil, nodes, order, 20)
    x, y = b.extract(soil, nodes, labels, order, 20)
    for a, z in zip(jax.tree.leaves(target), jax.tree.leaves(y.water), strict=True):
        np.testing.assert_array_equal(a, z)
    reference = jax.device_get(jax.jit(b.parent.predict)(parent, norm, dz, old, True))
    prediction = jax.jit(b.predict)
    aux = jax.device_get(prediction(p, norm, dz, x, False))
    coupled = jax.device_get(prediction(p, norm, dz, x, True))
    same = {k: difference(getattr(aux.water, k), v, k) for k, v in reference._asdict().items()}
    first = {k: difference(getattr(aux, k)[0], getattr(coupled, k)[0], k) for k in ("anchor", "q", "gain", "demand")}
    difference(aux.water.mc, aux.anchor, "mc")
    difference(coupled.water.mc, coupled.candidate, "mc")
    code = b.encode(p, norm, x.weather[:2, 0])
    one = jax.jit(b.decode)
    carried = {}
    for mode, out in zip(b.MODES, (aux, coupled), strict=True):
        state = jax.tree.map(lambda a: a[0, 0], x.initial)
        errors = {}
        for i in range(2):
            row = jax.tree.map(lambda a: a[i], code)
            state, pred = jax.device_get(one(p, dz, row, x.plant[i, 0, 0], state, x.reset[0], mode == "coupled"))
            for tag, values, other in (("water", pred.water, out.water), ("flux", pred, out)):
                for k, z in values._asdict().items():
                    if k == "water":
                        continue
                    name = tag + "_" + k
                    errors[name] = max(errors.get(name, 0.0), difference(z, getattr(other, k)[i, 0, 0], k))
            np.testing.assert_array_equal(state.mc, pred.water.mc[-1])
            np.testing.assert_array_equal(state.h, pred.water.h[-1])
            np.testing.assert_array_equal(state.roots, pred.water.roots)
            expected_us = pred.water.roots * np.clip(pred.water.profile[-1] / 0.8, 0.0, 1.0)
            expected_us[0] = 0.0
            difference(state.us, expected_us, "us")
            np.testing.assert_array_equal(state.us > 0, expected_us > 0)
        carried[mode] = errors
    return dict(
        previous=same, first=first, carried=carried, h_difference=float(np.abs(aux.water.h - coupled.water.h).max())
    )


def audit(x, out, window, arm, dz):
    idx = (slice(None), window, arm)
    actual = out.water
    h = actual.h[idx]
    roots = actual.roots[idx]
    profile = actual.profile[idx]
    mc = actual.mc[idx]
    wet = actual.node_wet[idx] > 0
    u = out.uptake[idx]
    q = out.q[idx]
    a = out.anchor[idx]
    g = out.gain[idx]
    t = out.demand[idx]
    flags = x.plant[idx][..., -1] > 0
    entering = np.vstack((x.initial.roots[window, arm], roots[:-1]))
    entering[flags] = x.reset[window]
    before = np.vstack((x.initial.mc[window, arm], mc.reshape(-1, 11)[:-1])).reshape(mc.shape)
    # Reset support at the year boundary, but shift us over all 48*length rows.
    r = entering
    us = np.empty_like(mc)
    for k in range(48):
        stress = np.clip(profile[:, k] / 0.8, 0.0, 1.0)
        stress[:, 0] = 0
        candidate = np.where(r != 0, stress, 0.0)
        total = candidate.sum(-1, keepdims=True)
        r = np.where(total > 0, candidate / np.where(total > 0, total, 1.0), r)
        us[:, k] = r * stress
    old = np.vstack((x.initial.us[window, arm], us.reshape(-1, 11)[:-1])).reshape(us.shape)
    old_h = old.sum(-1)
    gate = old_h > 1.0e-8
    expected_u = np.where(gate[..., None], t[..., None] * (old / np.where(gate, old_h, 1.0)[..., None]), 0.0)
    h_enter = np.r_[x.initial.h[window, arm], h.ravel()[:-1]].reshape(h.shape)
    np.testing.assert_array_equal(gate, h_enter > 1.0e-8)
    np.testing.assert_array_equal(u != 0.0, expected_u != 0.0)
    w = (dz + np.r_[dz[1:], 0.0]) / 2
    mixed = (1 - g) * a + g * (before + (q - expected_u) / w)
    proposed = np.where(wet, np.clip(mixed, b.day.WILT, b.day.SATURATION), b.day.WILT)
    predicted = np.where(wet.any(-1, keepdims=True), proposed, a)
    proof = dict(
        old_h=difference(old_h, h_enter, "h"),
        uptake=difference(u, expected_u, "uptake"),
        candidate=difference(out.candidate[idx], predicted, "mc"),
    )
    if flags.any():
        proof["year_first"] = difference(u[flags, 0], expected_u[flags, 0], "uptake")
    replay = previous.e.root_replay(entering, profile)
    for key, val in zip(("roots", "h", "growth"), replay, strict=True):
        proof[key] = difference(getattr(actual, key)[idx], val, key)
    return proof


def clock(p, norm, dz, x, length):
    flags = x.plant[..., -1]
    verify(len(flags) == length and np.isin(flags, (0, 1)).all(), "B14b clock")
    if length >= 365:
        np.testing.assert_array_equal(
            flags, np.broadcast_to((np.arange(length) % 365 == 0)[:, None, None], flags.shape)
        )
    record = dict(resets=int(flags.sum()), roots={})
    predict = jax.jit(b.predict)
    for mode in b.MODES:
        out = jax.device_get(predict(p, norm, dz, x, mode == "coupled"))
        maxima = {}
        for i in range(flags.shape[1]):
            for j in range(flags.shape[2]):
                for k, v in audit(x, out, i, j, dz).items():
                    maxima[k] = max(v, maxima.get(k, 0.0))
        record["roots"][mode] = maxima
        del out
    return record


def gradient(p, norm, dz, x):
    """Perturb the Q head on day one only; test the day-three end state."""
    code = b.encode(p, norm, x.weather[:3, 0])
    initial = jax.tree.map(lambda z: jnp.asarray(z[0, 0]), x.initial)
    w, bias = p["flux_out"]

    def objective(delta):
        def step(state, row):
            code_day, plant, offset = row
            par = dict(p, flux_out=(w, jnp.asarray(bias).at[:11].add(offset)))
            state, out = b.decode(par, dz, code_day, plant, state, x.reset[0], True)
            q = out.water
            flags = (
                q.node_wet > 0,
                q.profile > 0,
                q.profile >= 0.8,
                q.profile == 1.0,
                q.roots > 0,
                q.h > 1e-8,
                q.mc > b.day.WILT,
                q.mc >= b.day.SATURATION,
            )
            return state, flags

        end, flags = jax.lax.scan(step, initial, (code, x.plant[:3, 0, 0], jnp.stack((delta, 0.0, 0.0))))
        return end.mc.sum(), flags

    fun = jax.jit(objective)
    _, flags = fun(0.0)

    def scalar(z):
        return objective(z)[0]

    rev = float(jax.jit(jax.grad(scalar))(0.0))
    fwd = float(jax.jit(jax.jacfwd(scalar))(0.0))
    np.testing.assert_allclose(fwd, rev, rtol=1e-8, atol=1e-10)
    verify(np.isfinite(rev), "B14b finite derivative")
    rows = []
    for eps in (1e-5, 1e-6, 1e-7):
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
    verify(any(not v["changed"] for v in rows), "B14b same-branch check unavailable")
    return dict(ad=rev, jvp=fwd, differences=rows)
