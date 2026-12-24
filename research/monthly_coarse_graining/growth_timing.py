"""Descriptive timing checks on fixed station trajectories, never used to select weights."""

import numpy as np

from .delivery_capture import verify
from .growth_score import EPS, STOCK

WIDTHS = (3, 5)
LEVELS = (0.35, 0.50, 0.65)


def onset_years(x):
    """First two overlapping windows over a fraction of each series' own high growth rate.

    The first five years contain a prescribed founding event. Use 1966 onward.
    These are descriptive landmarks, not fitted ecological change points.
    """
    x = np.asarray(x)
    verify(x.shape == (50,) and np.isfinite(x).all(), "annual year-end stock")
    y = x[4:]
    out = {}
    for w in WIDTHS:
        rate = (y[w:] - y[:-w]) / w
        high = np.quantile(rate, 0.90)
        for level in LEVELS:
            mask = (rate > level * high) & (high > EPS)
            found = np.flatnonzero(mask[1:] & mask[:-1])
            out[w, level] = int(1966 + w // 2 + found[0]) if len(found) else None
    return out


def shift(model, reference):
    a, b = onset_years(model), onset_years(reference)
    available = [a[k] - b[k] for k in a if a[k] is not None and b[k] is not None]
    if len(available) != len(a):
        code = "unresolved"
    elif any(min(a[k], b[k]) == 1966 + k[0] // 2 for k in a):
        code = "left_censored"
    elif min(available) >= 2:
        code = "later"
    elif max(available) <= -2:
        code = "earlier"
    elif max(map(abs, available)) <= 1:
        code = "aligned"
    else:
        code = "sensitive"
    return dict(
        phase=code, center_ref=b[5, 0.5], center_pred=a[5, 0.5],
        min_shift=min(available, default=None), max_shift=max(available, default=None),
        **{
            f"{side}_{w}y_{round(level * 100)}": t[w, level]
            for side, t in (("ref", b), ("pred", a)) for w in WIDTHS for level in LEVELS
        },
    )


def consecutive(x):
    return "high" if np.all(x > EPS) else "low" if np.all(x < -EPS) else "mixed"


def diagnostic(model, reference):
    """Decompose inherited offsets and later net growth. No subtraction of MAEs."""
    pred, ref = map(np.asarray, (model, reference))
    verify(pred.shape == ref.shape == (50,) and np.isfinite((pred, ref)).all(), "one pair of trajectories")
    e = pred - ref
    increments = np.diff(e, prepend=0.0)
    blocks = increments.reshape(10, 5).sum(axis=1)
    annual = increments[35:]
    net = e[-1] - e[34]
    np.testing.assert_allclose(net, annual.sum(), rtol=1e-12, atol=1e-10)
    same = bool(e[34] * e[-1] > 0)
    widened = bool(abs(e[-1]) > abs(e[34]))
    return dict(
        **shift(pred, ref),
        ref_1995=float(ref[34]), pred_1995=float(pred[34]), ref_2010=float(ref[-1]), pred_2010=float(pred[-1]),
        offset=float(e[34]), growth=float(net), terminal=float(e[-1]),
        same_sign=same, widened=widened, same_and_wider=same and widened,
        reinforces=bool(e[34] * net > 0), bigger_growth=bool(abs(net) > abs(e[34])),
        positive_years=int((annual > EPS).sum()), negative_years=int((annual < -EPS).sum()),
        late_blocks=consecutive(blocks[7:]), after_founding=consecutive(blocks[1:]),
        **{f"net_bias_to_{1965 + 5 * i}": float(v) for i, v in enumerate(blocks)},
    )


def diagnose_panel(rows, sites, population):
    """Build per-pool tables, retaining the paired membership and exact denominators."""
    items, aggregate = [], []
    for j, pool in enumerate(STOCK):
        group = []
        for s in sites:
            pred, ref = rows[s]
            group.append(dict(**population, site=s, pool=pool, **diagnostic(pred[:, j], ref[:, j])))
        items.extend(group)
        if not group:
            continue
        stats = dict(**population, pool=pool, n=len(group))
        for key in ("same_sign", "widened", "same_and_wider", "reinforces", "bigger_growth"):
            stats[key] = sum(r[key] for r in group)
        for field in ("offset", "growth", "terminal"):
            stats[field + "_mae"] = float(np.mean([abs(r[field]) for r in group]))
            stats[field + "_bias"] = float(np.mean([r[field] for r in group]))
        for field, levels in (
            ("phase", ("earlier", "later", "aligned", "sensitive", "left_censored", "unresolved")),
            ("late_blocks", ("high", "low", "mixed")),
            ("after_founding", ("high", "low", "mixed")),
        ):
            for level in levels:
                stats[field + "_" + level] = sum(r[field] == level for r in group)
        aggregate.append(stats)
    return items, aggregate
