"""Yearly matched comparisons for D3. Keep coverage, signed errors and probe outcomes separate."""

import numpy as np

from .delivery_capture import verify

STOCK = ("AGB", "BGB")
CARBON = (*STOCK, "GPP", "NPP", "resp_maint", "resp_growth")
PROCESS = ("humrel", "qsurf", "shumdiag", "stempdiag")
WINDOWS = {"late": (1996, 2010), "end": (2010, 2010), "full": (1961, 2010), "early": (1961, 1995)}
MODES = ("strict", "signed")


def yearly(actual, target, process):
    """Both matrices start in 1961. Stocks are year-end observations, fluxes are yearly totals."""
    x, y, b = map(np.asarray, (actual, target, process))
    verify(x.shape == y.shape == (50, 6) and b.shape == (50, 4), "annual response dimensions")
    verify(all(np.isfinite(a).all() for a in (x, y, b)) and np.all(b >= 0), "invalid annual inputs")
    out = {}
    for span, (first, last) in WINDOWS.items():
        ix = slice(first - 1961, last - 1960)
        errors = x[ix] - y[ix]
        bias = errors.mean(axis=0)
        pieces = (
            ("mae", np.abs(errors).mean(axis=0)),
            ("bias", bias),
            ("persistent", np.abs(bias)),
            ("pred", x[ix].mean(axis=0)),
            ("ref", y[ix].mean(axis=0)),
        )
        scores = {f"{k}_{name}": float(v) for k, values in pieces for name, v in zip(CARBON, values, strict=True)}
        scores.update({f"mae_{name}": float(v) for name, v in zip(PROCESS, b[ix].mean(axis=0), strict=True)})
        out[span] = scores
    return out


def groups(roster, first, second):
    """Cumulative training-side station sets. These are never independent spatial tests."""
    a, b = set(first), set(second)
    verify(a <= b <= set(roster) and all(r["last"] in (1966, 1995) for r in roster.values()), "inconsistent cohorts")
    long = {s for s, v in roster.items() if v["last"] == 1995}
    verify(a <= long, "short site in first cohort")

    def select(ids):
        return tuple(k for k in roster if k in ids)

    return dict(
        long=select(long),
        initial=select(a),
        added=select(long - a),
        second=select(long & (b - a)),
        third=select(long - b),
        short=select(set(roster) - long),
    )


def _vectors(scores, sites, window):
    verify(
        len(sites) == len(set(sites)) and set(sites) <= set(scores) and window in WINDOWS,
        "incomplete comparison roster",
    )
    if not sites:
        return {}
    subset = [scores[site][window] for site in sites]
    verify(all(v.keys() == subset[0].keys() for v in subset), "metric mismatch")
    return {k: np.asarray([s[k] for s in subset], dtype=np.float64) for k in subset[0]}


def complete(scores, sites):
    """None denotes a recorded model failure. Missing results are a different condition."""
    verify(len(sites) == len(set(sites)) and set(sites) <= set(scores), "unfinished model or duplicate station")
    return tuple(s for s in sites if scores[s] is not None)


def average(scores, sites, window):
    ids = complete(scores, sites)
    values = _vectors(scores, ids, window)
    verify(all(np.isfinite(v).all() for v in values.values()), "invalid station score")
    return dict(n=len(ids), total=len(sites), values={k: float(v.mean()) for k, v in values.items()})


def matched(baseline, candidate, sites, window):
    """No pairwise deletion to hide a new failure. All of them disqualify a stability statement."""
    good_a = set(complete(baseline, sites))
    good_b = set(complete(candidate, sites))
    common = tuple(s for s in sites if s in good_a and s in good_b)
    a, b = _vectors(baseline, common, window), _vectors(candidate, common, window)
    verify(a.keys() == b.keys(), "mismatched models")
    out = dict(
        total=len(sites),
        prev=len(good_a),
        new=len(good_b),
        n=len(common),
        common=common,
        lost=sorted(good_a - good_b),
        gained=sorted(good_b - good_a),
        both_failed=sorted(set(sites) - (good_a | good_b)),
    )
    metrics = {}
    for key, old in a.items():
        new = b[key]
        delta = new - old
        verify(np.isfinite(delta).all(), "nonfinite pair")
        row = dict(
            before=float(old.mean()),
            after=float(new.mean()),
            delta=float(delta.mean()),
            median_delta=float(np.median(delta)),
        )
        if key.startswith(("mae_", "persistent_")):
            row.update(improved=int((delta < 0).sum()), equal=int((delta == 0).sum()), worsened=int((delta > 0).sum()))
            # Recompute each remaining mean directly; subtraction can cancel around a dominant site.
            if len(delta) > 1:
                leave = np.array([np.delete(delta, i).mean() for i in range(len(delta))])
                row.update(
                    loo_min=float(leave.min()), loo_max=float(leave.max()), worst_omission=common[leave.argmax()]
                )
        metrics[key] = row
    out["metrics"] = metrics
    out["both_lower_no_new_failure"] = (
        len(common) > 1
        and not out["lost"]
        and all(metrics["mae_" + name]["delta"] < 0 and metrics["mae_" + name]["loo_max"] < 0 for name in STOCK)
    )
    return out


def choice_counts(responses, method):
    """Report base and changed cases separately. Ties never become gains or successful choices."""
    verify(method in ("own", "shared"), "response comparison")
    rows = []
    signal = []
    for r in responses:
        if r is None:
            continue
        verify(tuple(a["target"] for a in r["choices"]) == ("base", "mixed_lo", "mixed_hi"), "three response choices")
        rows.extend(r["choices"])
        signal.extend(d for group in r["score"]["signals"].values() for d in group.values() if d["informative"])
    result = dict(
        attempted=len(responses),
        complete=len(rows) // 3,
        informative=len(signal),
        same_sign=sum(bool(x["same_direction"]) for x in signal),
    )
    for name, base in (("nominal", True), ("changed", False)):
        group = [s for s in rows if (s["target"] == "base") == base]
        chosen = [s for s in group if s[method] != "tie"]
        counts = dict(
            n=len(group),
            ties=len(group) - len(chosen),
            correct=sum(s[method] == s["target"] for s in chosen),
            wrong=sum(s[method] != s["target"] for s in chosen),
        )
        for which in ("fit", "future"):
            delta = np.asarray([s[f"{method}_{which}_delta"] for s in chosen], np.float64)
            verify(np.isfinite(delta).all(), "missing or numerical physical return")
            counts[which] = dict(
                improve=int((delta < 0).sum()), unchanged=int((delta == 0).sum()), worsen=int((delta > 0).sum())
            )
        result[name] = counts
    values = [r["score"] for r in responses if r is not None]
    result.update({k: float(np.mean([s[k] for s in values])) if values else None for k in ("A", "D")})
    return result
