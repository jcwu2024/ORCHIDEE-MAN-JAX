"""Read-only switch diagnostics on an actual D9 forecast. See ATLAS_RESPONSE.md.

The uninstrumented model computes all reported finite changes. The second
execution only returns existing model outputs. Offline replay never feeds
root weights or water status back into a forecast.
"""

import jax
import jax.numpy as jnp
import numpy as np

from . import large_loss, large_model, large_speed, root_replay
from .delivery_capture import verify


def cold(case, p, norm):
    end, daily = large_loss.unroll(
        p, norm, case.site, case.column, case.params, case.seed, case.days, signed=True, trace=False, remat=False
    )
    large_speed._check_trajectory(case, end, daily)
    return end, daily


def slice_case(case, i, j):
    return case._replace(days=jax.tree.map(lambda x: x[i:j], case.days))


def basic(case, p, norm, opening, q, *, first):
    params = case.params * q
    if first == 1:
        return cold(case._replace(params=params), p, norm)[1].obs
    state, prefix = opening
    days = slice_case(case, first - 1, None).days
    end, rest = large_model.hybrid_continue(
        case.site, state, params, days, p, norm, signed=True, trace=False, remat=False
    )
    whole = jax.tree.map(lambda x, y: jnp.concatenate((x, y)), prefix, rest)
    large_speed._check_trajectory(case, end, whole)
    return rest.obs


def observed(case, p, norm, opening, q, *, first):
    params = case.params * q
    if first == 1:
        day = jax.tree.map(lambda x: x[0], case.days)
        state, begin, entry = large_model.hybrid_first(case.site, case.column, params, case.seed, day, p, norm)
        prior = large_model.begin(p, case.column)
    else:
        state, prefix = opening
        prior = state
    suffix = slice_case(case, max(1, first - 1), None).days
    end, (daily, pred, canopy) = large_model.hybrid_continue(
        case.site, state, params, suffix, p, norm, signed=True, trace=True, remat=False
    )
    active = canopy.assimilate
    if first == 1:
        daily, pred = jax.tree.map(lambda a, b: jnp.concatenate((a[None], b)), (begin, entry), (daily, pred))
        active = jnp.concatenate((jnp.zeros_like(active[:1]), active))
        whole = daily
    else:
        whole = jax.tree.map(lambda a, b: jnp.concatenate((a, b)), prefix, daily)
    large_speed._check_trajectory(case, end, whole)
    carbon = daily.carbon
    extra = dict(
        wet=pred.wet,
        amount=pred.amount,
        moist=pred.end.shumdiag,
        root_end=pred.roots,
        supply=pred.end.humrel,
        growth=pred.end.growth,
        logit=pred.logit,
        photo=active,
        photo_count=daily.active,
        uncut=carbon.maintenance_uncut,
        water=carbon.limit_w,
        nitrogen=carbon.limit_n,
        available=carbon.available_carbon,
        balance=carbon.balance,
        enter_roots=prior.roots,
        enter_h=prior.humrel,
    )
    return daily.obs, extra


def tangent(fn, case, p, norm, opening, v):
    return jax.jvp(lambda q: fn(case, p, norm, opening, q), (jnp.ones(4),), (v,))


def observed_tangent(fn, case, p, norm, opening, v):
    # Keep the extra primals as true outputs so compilation cannot erase the instrumentation.
    return jax.jvp(lambda q: fn(case, p, norm, opening, q), (jnp.ones(4),), (v,), has_aux=True)


def backward(fn, case, p, norm, opening, q):
    return jax.grad(lambda t: fn(case, p, norm, opening, t)[-1, 2])(q)


def replay(x, reset, year):
    """Reconstruct uptake from recorded layer moisture. Check all returned controls."""
    moisture = np.asarray(x["moist"])
    n = len(moisture)
    verify(moisture.shape == (n, 48, 11) and n == len(year) and np.isfinite(moisture).all(), "profile shape")
    np.testing.assert_array_equal(moisture, np.where(x["wet"] > 0, x["amount"], 0.0))
    incoming = np.vstack([x["enter_roots"], x["root_end"][:-1]])
    incoming = np.where(np.asarray(year)[:, None], reset, incoming)
    leaves = np.empty_like(moisture)
    total = np.empty((n, 48))
    support = np.empty_like(moisture, dtype=bool)
    stress = np.clip(moisture / root_replay.PCENT, 0.0, 1.0)
    stress[:, :, 0] = 0.0
    r = incoming
    # All days are separate rows, initialized with the actual previous day.
    for k in range(48):
        mask = support[:, k] = r != 0
        c = np.where(mask, stress[:, k], 0.0)
        t = total[:, k] = c.sum(axis=1)
        divisor = np.where(t > 0, t, 1.0)
        r = leaves[:, k] = np.where(t[:, None] > 0, c / divisor[:, None], r)
    hum = (leaves * stress).sum(-1)
    growth = (leaves * moisture).sum(-1)
    mapped = np.max(np.where(support, x["wet"], -np.inf), axis=-1)
    actual = {"root_end": leaves[:, -1], "supply": hum, "growth": growth, "logit": mapped}
    delta = {}
    for k, v in actual.items():
        np.testing.assert_allclose(x[k], v, atol=5e-13, rtol=0)
        delta[k] = float(np.max(abs(x[k] - v)))
    np.testing.assert_array_equal(x["root_end"] != 0, leaves[:, -1] != 0)
    np.testing.assert_array_equal(x["photo"].sum(axis=1), x["photo_count"])
    return dict(
        support=support,
        roots=leaves,
        normalizer=total,
        entry=incoming,
        inlet_h=np.r_[x["enter_h"], x["supply"].ravel()[:-1]].reshape(n, 48),
    ), delta


def switches(obs, x):
    """Only branches directly observed or recovered from the exact root rule."""
    return {
        "wet": x["wet"] > 0,
        "root_wet": (x["wet"] > 0) & x["support"],
        "saturated": (x["moist"] >= root_replay.PCENT) & x["support"],
        "root_support": x["support"],
        "normalize": x["normalizer"] > 0,
        "assimilate": x["photo"],
        "daily_gpp_sign": np.sign(obs[:, 0]),
        "limiting_resource": np.sign(x["water"] - x["nitrogen"]),
        "temperature_uncut": x["uncut"],
    }


def changes(ref, other, first):
    verify(ref.keys() == other.keys(), "branch keys")
    events = {}
    for k, b in ref.items():
        y = other[k]
        verify(b.shape == y.shape and b.ndim in (1, 2, 3), "aligned branches")
        mask = b != y
        n = int(mask.sum())
        if not n:
            events[k] = dict(changes=0)
            continue
        pos = np.unravel_index(np.argmax(mask), mask.shape)
        day = first + int(pos[0])
        slot = int(pos[1]) + 1 if mask.ndim > 1 else None
        events[k] = dict(
            changes=n,
            day=day,
            slot=slot,
            clock=48 * (day - 1) + (slot or 48),
            layer=int(pos[2]) + 1 if mask.ndim > 2 else None,
            original=int(b[pos]),
            perturbed=int(y[pos]),
        )
    return events


def derived(y, t, lo, hi, h):
    verify(y.shape == t.shape == lo.shape == hi.shape and y.ndim == 2 and y.shape[1] == 6, "daily response")
    verify(np.isfinite([y, t, lo, hi]).all() and h > 0, "finite perturbation")
    central = (hi - lo) / (2 * h)
    return dict(
        base=y,
        jvp=t,
        minus_change=lo - y,
        plus_change=hi - y,
        left=(y - lo) / h,
        right=(hi - y) / h,
        central=central,
        scaled=abs(central - t) / (1e-6 + 1e-4 * np.maximum(abs(central), abs(t))),
        minus_remainder=abs(lo - y + h * t),
        plus_remainder=abs(hi - y - h * t),
    )


def summarize(y, t, lo, hi, h, first):
    v = derived(y, t, lo, hi, h)
    j = np.flatnonzero(np.any(v["scaled"] > 1.0, axis=1))

    def aggregate(x):
        out = x.mean(0)
        out[2:4] = x[-1, 2:4]
        return out[None, :]

    w = derived(*[aggregate(x) for x in (y, t, lo, hi)], h)
    return dict(
        first_day=first,
        last_day=first + len(y) - 1,
        first_over=int(j[0]) + first if len(j) else None,
        days_over=len(j),
        max_scaled=v["scaled"].max(0).tolist(),
        window={k: x[0].tolist() for k, x in w.items()},
        checkpoints={
            str(day): {k: x[day - first].tolist() for k, x in v.items()}
            for day in sorted({first, 227, 365, 367, 390, 393, 637, 638, 730, first + len(y) - 1})
            if first <= day < first + len(y)
        },
    )
