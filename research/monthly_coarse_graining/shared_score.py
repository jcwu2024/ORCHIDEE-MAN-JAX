"""The predeclared spatial metrics. All comparisons use each site's physical base."""

import numpy as np

from .compact_run import OBS
from .daily_joint import MONTH
from .delivery_capture import verify

FLOOR = (0.25, 0.20, 1.0, 1.0, 0.10, 0.05)
STOCK = (2, 3)


def rms(a):
    return np.sqrt(np.mean(np.square(a)))


def periods(a):
    """Twelve noleap month means of flux per year and one end stock per year."""
    a = np.asarray(a)
    verify(a.ndim == 2 and a.shape[1] == len(OBS) and len(a) > 0 and len(a) % 365 == 0, "calendar years")
    verify(np.isfinite(a).all(), "nonfinite observation")
    years = a.reshape(-1, 365, len(OBS))
    starts = np.r_[0, np.flatnonzero(np.diff(MONTH)) + 1]
    means = np.add.reduceat(years, starts, axis=1) / np.bincount(MONTH)[None, :, None]
    return tuple(years[:, -1, j] if j in STOCK else means[:, :, j].ravel() for j in range(len(OBS)))


def score(physical, forecast):
    verify(set(physical) == set(forecast) and "base" in physical and len(physical) > 1, "complete matched arms")
    n = len(physical["base"])
    ref, pred = {}, {}
    for k in physical:
        verify(n == len(physical[k]) == len(forecast[k]), "same period")
        ref[k], pred[k] = periods(physical[k]), periods(forecast[k])
    scales = np.maximum([rms(z) for z in ref["base"]], FLOOR)
    trajectory, response, signals = {}, {}, {}
    for k in physical:
        trajectory[k] = {}
        if k != "base":
            response[k], signals[k] = {}, {}
        for j, name in enumerate(OBS):
            err = pred[k][j] - ref[k][j]
            trajectory[k][name] = float(rms(err) / scales[j])
            if k == "base":
                continue
            base_err = pred["base"][j] - ref["base"][j]
            response[k][name] = float(rms(err - base_err) / scales[j])

            def delta(z, j=j, k=k):
                x = z[k][:, j] - z["base"][:, j]
                return float(x[-1] if j in STOCK else x.sum())

            a, b = delta(physical), delta(forecast)
            bound = float(0.01 * scales[j] * (1 if j in STOCK else n))
            signals[k][name] = dict(
                physical=a,
                predicted=b,
                threshold=bound,
                informative=abs(a) >= bound,
                same_direction=bool(np.sign(a) == np.sign(b)),
            )

    def average(table):
        return float(np.mean([x for v in table.values() for x in v.values()]))

    a, d = average(trajectory), average(response)
    return dict(
        A=a,
        D=d,
        selection=a + 10 * d,
        unweighted=a + d,
        scale=dict(zip(OBS, scales.tolist(), strict=True)),
        trajectory=trajectory,
        response=response,
        signals=signals,
        many_zero_days=bool((physical["base"][:, 0] == 0).sum() >= 30),
    )


def summarize(rows):
    """Rows are successful sites, never pooled site-days."""
    verify(len(rows) > 0, "no complete site")
    stats = {}
    for k in ("A", "D", "selection", "unweighted"):
        values = [r[k] for r in rows.values()]
        stats[k] = dict(
            mean=float(np.mean(values)),
            median=float(np.median(values)),
            maximum=float(max(values)),
            worst_site=max(rows, key=lambda s: rows[s][k]),
        )
    signals = {}
    for name in OBS:
        pairs = [arm[name] for r in rows.values() for arm in r["signals"].values()]
        used = [s for s in pairs if s["informative"]]
        signals[name] = dict(total=len(pairs), informative=len(used), correct=sum(s["same_direction"] for s in used))
    return dict(n=len(rows), metrics=stats, directions=signals)


def summary(sites):
    completed = {s: r["score"] for s, r in sites.items() if r["status"] == "ok"}
    by_status = {}
    for r in sites.values():
        by_status[r["status"]] = by_status.get(r["status"], 0) + 1
    result = dict(planned=len(sites), status=by_status, successful=len(completed))
    if completed:
        result.update(all=summarize(completed))
        for group, flag in (("at_least_30", True), ("below_30", False)):
            subset = {s: r for s, r in completed.items() if r["many_zero_days"] == flag}
            if subset:
                result[group] = summarize(subset)
    return result


def compare(reports):
    """Choose by completeness then mean A + 10D, preserving registration order on ties."""
    verify(len(reports) > 0, "candidates")
    first = next(iter(reports.values()))
    common = set(first["sites"])
    eligible = {}
    for name, r in reports.items():
        verify(r["roster"] == first["roster"] and r["roster"]["group"] == "validation", "validation cohort")
        verify(set(r["sites"]) == set(first["sites"]), "missing scheduled site")
        ok = {s: entry["score"] for s, entry in r["sites"].items() if entry["status"] == "ok"}
        common &= ok.keys()
        if ok:
            eligible[name] = summarize(ok)
    verify(len(eligible) > 0, "no eligible validation candidates")

    def ranking(key):
        return sorted(eligible, key=lambda k: (-eligible[k]["n"], eligible[k]["metrics"][key]["mean"]))

    shared = (
        {k: summarize({s: r["sites"][s]["score"] for s in sorted(common)}) for k, r in reports.items()}
        if common
        else {}
    )
    return dict(
        winner=ranking("selection")[0],
        ranking=ranking("selection"),
        unweighted=ranking("unweighted"),
        candidates=eligible,
        common_sites=sorted(common),
        common=shared,
    )
