"""Use the frozen six-observation criterion separately from Taylor diagnostics."""

import numpy as np

from .. import eco_case


def score(x):
    x = np.asarray(x)
    if x.ndim != 2 or x.shape[1] != 6 or not len(x):
        raise ValueError("expected a daily six-column series")
    y = x.mean(axis=0)
    y[2:4] = x[-1, 2:4]
    return y


def defect(y, jvp, minus, plus, h):
    left, right, central = eco_case.differences(minus, y, plus, h)
    ag, al, ar, ac = map(score, (jvp, left, right, central))
    gap = eco_case.gap(ag, ac)
    daily = eco_case.gap(jvp, central)
    # Per-column daily vectors. Keep native units separate. R is the actual Taylor remainder.
    delta = np.stack((minus - y, plus - y))
    projection = np.array([-h, h])[:, None, None] * jvp[None]
    remainder = np.linalg.norm(delta - projection, axis=1)
    raw = np.linalg.norm(delta, axis=1)
    linear = np.linalg.norm(projection, axis=1)
    return dict(
        jvp=ag,
        left=al,
        right=ar,
        central=ac,
        gap=gap,
        daily_max=daily.max(axis=0),
        delta=raw,
        linear=linear,
        remainder=remainder,
    )


def orders(steps, remainder):
    """Orders only on pairs with nonzero finite remainders, with a separate validity mask."""
    r = np.asarray(remainder)
    s = np.asarray(steps)
    if s.shape != (len(r),) or not np.all(s[:-1] > s[1:]) or np.any(s <= 0):
        raise ValueError("expected descending positive steps")
    valid = (r > 0) & np.isfinite(r)
    good = valid[:-1] & valid[1:]
    denominator = np.log(s[:-1] / s[1:]).reshape((-1,) + (1,) * (r.ndim - 1))
    z = np.log(np.where(valid, r, 1.0))
    return np.where(good, (z[:-1] - z[1:]) / denominator, 0.0), good


def changes(reference, candidate):
    """One-based first coordinate and total differing entries for every changed mask."""
    if reference.keys() != candidate.keys():
        raise ValueError("mask keys")
    rows = []
    for k, x in reference.items():
        y = candidate[k]
        if x.shape != y.shape:
            raise ValueError("mask shape")
        diff = x != y
        n = int(diff.sum())
        if n:
            coord = np.unravel_index(diff.argmax(), diff.shape)
            rows.append(
                dict(mask=k, total=n, first=[int(v) + 1 for v in coord], base=int(x[coord]), side=int(y[coord]))
            )
    return rows
