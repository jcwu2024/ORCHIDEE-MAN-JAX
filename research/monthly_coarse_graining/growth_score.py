"""Site-level D4 error budgets and paired comparisons. All stock units are t DM/ha."""

import numpy as np

from .delivery_capture import verify
from .large_eval_score import CARBON, PROCESS, STOCK, WINDOWS

EPS = 1e-9
PAIRS = (
    ("m96", "m96-18"), ("lstm", "lstm-18"), ("m96-18", "lstm-18"),
    ("m96", "lstm"), ("m48", "m96"), ("m48", "m96-18"), ("m48", "lstm-18"),
    ("m96", "lstm-18"),
)
OBJECTIVES = ("mae", "annual_growth_mae", "net_growth_abs")


def annual_growth(stock):
    x = np.asarray(stock, dtype=float)
    verify(x.shape == (50, 2) and np.isfinite(x).all(), "expected 50 two-pool year-ends")
    return np.diff(x, axis=0, prepend=np.zeros((1, 2)))


def pair_columns(keys, vals, prefix):
    return {f"{prefix}_{key}": float(v) for key, v in zip(keys, vals, strict=True)}


def metrics(pred, ref, process=None):
    """Compare annual increments and cumulative changes from each run's OWN previous endpoint."""
    x, y = map(np.asarray, (pred, ref))
    verify(x.shape == y.shape == (50, 6) and np.isfinite(x).all() and np.isfinite(y).all(), "annual carbon arrays")
    if process is not None:
        verify(process.shape == (50, 4) and np.isfinite(process).all() and np.all(process >= 0), "process errors")
    error = x - y
    dx, dy = (annual_growth(z[:, :2]) for z in (x, y))
    out = {}
    for name, (first, last) in WINDOWS.items():
        i, j = first - 1961, last - 1960
        segment = error[i:j]
        inherited = error[i - 1, :2] if i else np.zeros(2)
        growth = (dx[i:j] - dy[i:j]).sum(axis=0)
        np.testing.assert_allclose(inherited + growth, error[j - 1, :2], rtol=1e-12, atol=1e-10)
        row = {
            **pair_columns(CARBON, np.abs(segment).mean(axis=0), "mae"),
            **pair_columns(CARBON, segment.mean(axis=0), "bias"),
            **pair_columns(CARBON, np.abs(segment.mean(axis=0)), "persistent"),
            **pair_columns(CARBON, y[i:j].mean(axis=0), "ref"),
            **pair_columns(STOCK, np.abs(dx[i:j] - dy[i:j]).mean(axis=0), "annual_growth_mae"),
            **pair_columns(STOCK, np.abs(growth), "net_growth_abs"),
            **pair_columns(STOCK, growth, "net_growth_bias"),
            **pair_columns(STOCK, dy[i:j].sum(axis=0), "net_growth_ref"),
            **pair_columns(STOCK, inherited, "start_bias"),
            **pair_columns(STOCK, segment[-1, :2], "end_bias"),
        }
        if process is not None:
            row.update(pair_columns(PROCESS, process[i:j].mean(axis=0), "mae"))
        out[name] = row
    return out


def selected(records, labels, sites):
    """Select paired valid forecasts in declared order, never drop failed cases from registration."""
    return tuple(s for s in sites if all(records[label].get(s) is not None for label in labels))


def cover(refs, eligible, before, after):
    base = tuple(s for s in eligible if refs[s] is not None)
    a = set(s for s in base if before.get(s) is not None)
    b = set(s for s in base if after.get(s) is not None)
    return dict(
        total=len(eligible), reference=len(base), reference_failed=len(eligible) - len(base),
        before_ok=len(a), after_ok=len(b), before_failed=len(base) - len(a), after_failed=len(base) - len(b),
        paired=len(a & b), lost=",".join(s for s in base if s in a - b), regained=",".join(s for s in base if s in b - a),
    )


def summary(records, sites, period):
    if not sites:
        return {}
    data = [records[s][period] for s in sites]
    keys = tuple(data[0])
    verify(all(tuple(x) == keys for x in data), "incompatible metrics")
    means = np.mean([[r[k] for k in keys] for r in data], axis=0)
    result = dict(zip(keys, map(float, means), strict=True))
    for key in STOCK:
        vals = [row["mae_" + key] for row in data]
        result["median_mae_" + key] = float(np.median(vals))
        result["p90_mae_" + key] = float(np.quantile(vals, 0.9))
        result["max_mae_" + key] = float(max(vals))
        result["worst_" + key] = sites[int(np.argmax(vals))]
    return result


def paired(before, after, sites, period, metric, lost):
    """Return positive gains for error reductions, plus all leave-one-out extrema."""
    verify(metric in OBJECTIVES and period in WINDOWS, "unknown objective")
    result = dict(n=len(sites))
    if not sites:
        return result

    def array(rows):
        return np.array([[rows[s][period][metric + "_" + k] for k in STOCK] for s in sites], dtype=float)

    left, right = array(before), array(after)
    verify(np.isfinite(left).all() and np.isfinite(right).all() and min(left.min(), right.min()) >= 0, "invalid loss")
    gain = left - right
    mean = gain.mean(axis=0)
    result["both_improved"] = int(np.all(gain > EPS, axis=1).sum())
    result["both_worse"] = int(np.all(gain < -EPS, axis=1).sum())
    result["no_worse"] = bool(not lost and np.all(mean >= -EPS))
    result["stable"] = False
    loo = (gain.sum(axis=0) - gain) / (len(sites) - 1) if len(sites) > 1 else None
    if loo is not None:
        result["stable"] = bool(not lost and np.all(mean > EPS) and np.all(loo > EPS))
    for j, name in enumerate(STOCK):
        v = gain[:, j]
        fields = dict(
            before=float(left[:, j].mean()), after=float(right[:, j].mean()), gain=float(mean[j]),
            improved=int((v > EPS).sum()), worse=int((v < -EPS).sum()), tied=int((abs(v) <= EPS).sum()),
            median_gain=float(np.median(v)), best_site=sites[int(v.argmax())], worst_site=sites[int(v.argmin())],
        )
        if loo is not None:
            a = loo[:, j]
            fields.update(
                min_loo=float(a.min()), max_loo=float(a.max()), omit_min=sites[int(a.argmin())], omit_max=sites[int(a.argmax())],
            )
        result.update({f"{key}_{name}": val for key, val in fields.items()})
    return result


def trajectory(records, sites):
    """Yearly station means, medians and upper tail on the SAME complete panel."""
    if not sites:
        return []
    x = np.stack([records[s][0] for s in sites])
    y = np.stack([records[s][1] for s in sites])
    de = np.stack([annual_growth(a[:, :2]) - annual_growth(b[:, :2]) for a, b in zip(x, y, strict=True)])
    e = x - y
    rows = []
    for i in range(50):
        rows.append(dict(
            year=1961 + i, n=len(sites),
            **pair_columns(CARBON, y[:, i].mean(axis=0), "ref"),
            **pair_columns(CARBON, x[:, i].mean(axis=0), "pred"),
            **pair_columns(CARBON, np.abs(e[:, i]).mean(axis=0), "mae"),
            **pair_columns(STOCK, np.abs(de[:, i]).mean(axis=0), "annual_growth_mae"),
            **pair_columns(STOCK, np.median(np.abs(e[:, i, :2]), axis=0), "median_mae"),
            **pair_columns(STOCK, np.quantile(np.abs(e[:, i, :2]), 0.90, axis=0), "p90_mae"),
        ))
    return rows
