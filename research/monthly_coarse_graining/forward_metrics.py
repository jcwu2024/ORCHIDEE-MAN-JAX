"""Pure NumPy metrics for complete 1963–2010 independent site trajectories."""

import numpy as np

from . import daily_inverse as inverse
from .compact_run import OBS
from .compact_score import metrics
from .delivery_capture import verify
from .shared_score import FLOOR, STOCK, periods, rms
from .shared_transfer import direction, project

ARMS = ("base", "truth", "main", "metric")
REPLAYS = ("base", "main", "metric")
START = 1963
END = 2010
DAYS = (END - START + 1) * 365
CALIBRATION_WINDOW = "1963-1965"
PRIMARY_WINDOW = "1969-2010"
WINDOWS = {
    CALIBRATION_WINDOW: (1963, 1965),
    "1966-1968": (1966, 1968),
    PRIMARY_WINDOW: (1969, 2010),
    "1987-2010": (1987, 2010),
    "2005-2010": (2005, 2010),
    "1963-2010": (1963, 2010),
}
COMPARISONS = {
    "main_vs_base": ("base", "main"),
    "metric_vs_base": ("base", "metric"),
    "metric_vs_main": ("main", "metric"),
}
ZERO_FIELDS = ("physical_zeros", "predicted_zeros", "missed_zeros", "false_zeros", "zero_mismatches")


def checked(arrays):
    verify(isinstance(arrays, dict) and set(arrays) <= set(ARMS), "unknown trajectory arm")
    result = {}
    for name, value in arrays.items():
        verify(
            isinstance(value, np.ndarray)
            and value.shape == (DAYS, len(OBS))
            and value.dtype.kind in "fiu"
            and np.isfinite(value).all(),
            f"{name}: expected a complete finite 48-year daily array",
        )
        result[name] = np.asarray(value, dtype=np.float64)
    return result


def daily_metrics(reference, candidate):
    result = metrics(reference, candidate)
    for values in result["metrics"].values():
        pct = values["percent"]
        verify(pct is None or np.isfinite(pct), "nonfinite percent")
        values["abs_percent"] = None if pct is None else abs(pct)
    result["zero_mismatches"] = result["missed_zeros"] + result["false_zeros"]
    return result


def physical_loss(reference, candidate, clean, sigma):
    residual = (project(candidate) - clean) / sigma
    return dict(
        observations=len(clean),
        rms_in_sigma=float(rms(residual)),
        half_sum_squares=float(residual @ residual / 2),
        daily=daily_metrics(reference, candidate),
    )


def compare_loss(replays, before, after):
    if replays[before] is None or replays[after] is None:
        return None
    b, a = replays[before]["rms_in_sigma"], replays[after]["rms_in_sigma"]
    return dict(
        before=b,
        after=a,
        difference=a - b,
        ratio=None if b == 0 else float(np.divide(a, b)),
        direction=direction(b, a),
    )


def normalized_rmse(reference, candidate, scale):
    if scale is None:
        return None
    a, b = periods(reference), periods(candidate)
    return dict(zip(OBS, (float(rms(y - x) / s) for x, y, s in zip(a, b, scale, strict=True)), strict=True))


def hybrid_pair(reference, candidate, scale):
    by_field = normalized_rmse(reference, candidate, scale)
    return dict(
        daily=daily_metrics(reference, candidate),
        normalized_rmse=by_field,
        mean_normalized_rmse=None if by_field is None else float(np.mean(list(by_field.values()))),
    )


def response(physical, hybrid, scale, days):
    """Subtract truth and base separately in each model before comparing their response."""
    p = physical["truth"] - physical["base"] if {"base", "truth"} <= set(physical) else None
    h = hybrid["truth"] - hybrid["base"] if {"base", "truth"} <= set(hybrid) else None
    paired = p is not None and h is not None
    normalized = normalized_rmse(p, h, scale) if paired else None
    fields = {}
    for i, name in enumerate(OBS):

        def magnitude(delta):
            if delta is None:
                return None
            return float(delta[-1, i] if i in STOCK else delta[:, i].sum())

        a, b = magnitude(p), magnitude(h)
        threshold = None if scale is None else float(0.01 * scale[i] * (1 if i in STOCK else days))
        informative = None if a is None or threshold is None else abs(a) >= threshold
        same = None if not informative or b is None else bool(np.sign(a) == np.sign(b))
        difference = None if not paired else b - a
        percent = None if not paired or a == 0 else float(np.divide(difference, a) * 100)
        fields[name] = dict(
            statistic="end" if i in STOCK else "sum",
            physical_change=a,
            hybrid_change=b,
            difference=difference,
            percent=percent,
            abs_percent=None if percent is None else abs(percent),
            threshold=threshold,
            informative=informative,
            same_direction=same,
            normalized_rmse=None if normalized is None else normalized[name],
        )
    return dict(
        physical_available=p is not None, hybrid_available=h is not None, paired_available=paired, fields=fields
    )


def window_metrics(physical, hybrid, first, last):
    start, stop = (first - START) * 365, (last - START + 1) * 365
    days = stop - start
    p = {k: v[start:stop] for k, v in physical.items()}
    h = {k: v[start:stop] for k, v in hybrid.items()}
    scale = np.maximum([rms(v) for v in periods(p["base"])], FLOOR) if "base" in p else None
    losses = dict.fromkeys(REPLAYS)
    if "truth" in p:
        clean = project(p["truth"])
        sigma = inverse.normalize(clean)
        for name in REPLAYS:
            if name in p:
                losses[name] = physical_loss(p["truth"], p[name], clean, sigma)
    compared = {key: compare_loss(losses, *arms) for key, arms in COMPARISONS.items()}
    hybrid_pairs = {k: hybrid_pair(p[k], h[k], scale) if k in p and k in h else None for k in ARMS}
    return dict(
        first_year=first,
        last_year=last,
        years=last - first + 1,
        days=days,
        observations=26 * (last - first + 1),
        physical=losses,
        comparisons=compared,
        hybrid=hybrid_pairs,
        base_scale=None if scale is None else dict(zip(OBS, scale.tolist(), strict=True)),
        response=response(p, h, scale, days),
        zero_days={
            name: {k: int((z[k][:, 0] == 0).sum()) if k in z else None for k in ARMS}
            for name, z in (("physical", p), ("hybrid", h))
        },
    )


def site_metrics(physical, hybrid):
    """Score available arms only; missing keys encode unavailable complete trajectories."""
    physical, hybrid = checked(physical), checked(hybrid)
    # A nonrepresentable arithmetic result is an invalid metric, not JSON infinity.
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        windows = {name: window_metrics(physical, hybrid, *years) for name, years in WINDOWS.items()}
    short, long = windows[CALIBRATION_WINDOW]["comparisons"], windows[PRIMARY_WINDOW]["comparisons"]
    reversal = {}
    for k in COMPARISONS:
        a = None if short[k] is None else short[k]["direction"]
        b = None if long[k] is None else long[k]["direction"]
        reversal[k] = dict(
            short=a,
            long=b,
            improved_then_degraded=None if a is None or b is None else a == "improved" and b == "degraded",
        )
    n = len(physical) + len(hybrid)
    return dict(
        status="empty" if n == 0 else "complete" if n == 2 * len(ARMS) else "partial",
        availability={name: {k: k in z for k in ARMS} for name, z in (("physical", physical), ("hybrid", hybrid))},
        windows=windows,
        short_to_long=reversal,
    )


def distribution(values):
    """One equally weighted value per available site, with the absolute worst identified."""
    items = [(site, v) for site, v in values.items() if v is not None]
    if not items:
        return dict(
            n=0,
            missing=len(values),
            mean=None,
            median=None,
            p10=None,
            p90=None,
            p95=None,
            min=None,
            max=None,
            worst_site=None,
            worst_value=None,
        )
    x = np.asarray([v for _, v in items], dtype=np.float64)
    verify(np.isfinite(x).all(), "nonfinite aggregate")
    worst = int(np.argmax(abs(x)))
    return dict(
        n=len(x),
        missing=len(values) - len(x),
        mean=float(np.mean(x)),
        median=float(np.median(x)),
        p10=float(np.percentile(x, 10)),
        p90=float(np.percentile(x, 90)),
        p95=float(np.percentile(x, 95)),
        min=float(x.min()),
        max=float(x.max()),
        worst_site=items[worst][0],
        worst_value=float(x[worst]),
    )


def stat(rows, value):
    return distribution({site: None if row is None else value(row) for site, row in rows.items()})


def coverage(rows):
    available = [site for site, row in rows.items() if row is not None]
    return dict(common=len(available), missing=len(rows) - len(available), common_sites=available)


def pair_summary(rows, *, loss):
    result = coverage(rows)
    if loss:
        result["rms_in_sigma"] = stat(rows, lambda r: r["rms_in_sigma"])
        result["half_sum_squares"] = stat(rows, lambda r: r["half_sum_squares"])
    else:
        result["mean_normalized_rmse"] = stat(rows, lambda r: r["mean_normalized_rmse"])
        result["normalized_sites"] = [
            site for site, r in rows.items() if r is not None and r["normalized_rmse"] is not None
        ]
    fields = {}
    for name in OBS:
        fields[name] = {
            k: stat(rows, lambda r: r["daily"]["metrics"][name][k])
            for k in ("physical", "predicted", "difference", "percent", "abs_percent", "daily_rmse")
        }
        if not loss:
            fields[name]["normalized_rmse"] = stat(
                rows, lambda r: None if r["normalized_rmse"] is None else r["normalized_rmse"][name]
            )
    result["fields"] = fields
    result["zero_gpp"] = {k: stat(rows, lambda r: r["daily"][k]) for k in ZERO_FIELDS}
    return result


def comparison_summary(rows):
    result = coverage(rows)
    result["improvement"] = {
        key: sum(r is not None and r["direction"] == key for r in rows.values())
        for key in ("improved", "same", "degraded")
    }
    for key in ("before", "after", "difference", "ratio"):
        result[key] = stat(rows, lambda r: r[key])
    return result


def response_summary(rows):
    physical = {s: r if r["physical_available"] else None for s, r in rows.items()}
    hybrid = {s: r if r["hybrid_available"] else None for s, r in rows.items()}
    paired = {s: r if r["paired_available"] else None for s, r in rows.items()}
    result = dict(physical=coverage(physical), hybrid=coverage(hybrid), paired=coverage(paired), fields={})
    for name in OBS:
        available = [r["fields"][name] for r in rows.values()]
        informed = [r for r in available if r["informative"]]
        directions = [r for r in informed if r["same_direction"] is not None]
        result["fields"][name] = dict(
            physical_change=stat(physical, lambda r: r["fields"][name]["physical_change"]),
            hybrid_change=stat(hybrid, lambda r: r["fields"][name]["hybrid_change"]),
            **{
                k: stat(paired, lambda r: r["fields"][name][k])
                for k in ("difference", "percent", "abs_percent", "normalized_rmse")
            },
            informative_physical=len(informed),
            informative_paired=len(directions),
            correct_direction=sum(r["same_direction"] for r in directions),
            wrong_direction=sum(not r["same_direction"] for r in directions),
            informative_unpaired=len(informed) - len(directions),
            uninformative_physical=sum(r["informative"] is False for r in available),
            uninformative_paired=sum(
                r is not None and r["fields"][name]["informative"] is False for r in paired.values()
            ),
        )
    return result


def summarize_window(rows, first, last):
    n = (last - first + 1) * 365
    return dict(
        first_year=first,
        last_year=last,
        years=last - first + 1,
        days=n,
        observations=26 * (last - first + 1),
        physical={k: pair_summary({s: r["physical"][k] for s, r in rows.items()}, loss=True) for k in REPLAYS},
        comparisons={k: comparison_summary({s: r["comparisons"][k] for s, r in rows.items()}) for k in COMPARISONS},
        hybrid={k: pair_summary({s: r["hybrid"][k] for s, r in rows.items()}, loss=False) for k in ARMS},
        response=response_summary({s: r["response"] for s, r in rows.items()}),
        zero_days={
            name: {k: stat(rows, lambda r: r["zero_days"][name][k]) for k in ARMS} for name in ("physical", "hybrid")
        },
    )


def summarize(rows):
    """Aggregate only submitted site records, with no imputation or station-day pooling."""
    verify(
        isinstance(rows, dict) and all(set(r["windows"]) == set(WINDOWS) for r in rows.values()), "site metric records"
    )
    availability = {
        name: {k: coverage({s: r if r["availability"][name][k] else None for s, r in rows.items()}) for k in ARMS}
        for name in ("physical", "hybrid")
    }
    windows = {
        name: summarize_window({s: r["windows"][name] for s, r in rows.items()}, *years)
        for name, years in WINDOWS.items()
    }
    reversal = {}
    for k in COMPARISONS:
        items = {s: r["short_to_long"][k] for s, r in rows.items()}
        valid = {s: r for s, r in items.items() if r["improved_then_degraded"] is not None}
        changed = [s for s, r in valid.items() if r["improved_then_degraded"]]
        reversal[k] = dict(
            common=len(valid),
            missing=len(rows) - len(valid),
            short_improved=sum(r["short"] == "improved" for r in valid.values()),
            long_degraded=sum(r["long"] == "degraded" for r in valid.values()),
            improved_then_degraded=len(changed),
            improved_then_degraded_sites=changed,
        )
    return dict(
        planned_sites=len(rows),
        availability=availability,
        primary_window=PRIMARY_WINDOW,
        windows=windows,
        short_to_long=reversal,
    )
