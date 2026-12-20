"""Descriptive diagnostics for paired, archived half-hour trajectories only."""

from typing import NamedTuple

import numpy as np

from .delivery_capture import verify

GATE = 1e-8
STEPS = 48
PAIRS = (("vc110", "base"), ("base", "vc90"), ("vc110", "vc90"))


class Spans(NamedTuple):
    start: np.ndarray
    mid: np.ndarray
    stop: np.ndarray
    boundary: int
    singletons: int

    @property
    def crossing(self):
        return self.start // STEPS != (self.stop - 1) // STEPS


def spans(sw):
    """Complete illuminated intervals in source order, including those crossing midnight."""
    verify(sw.ndim == 2 and sw.shape[1] == STEPS and np.all(np.isfinite(sw) & (sw >= 0)), "radiation")
    light = sw.ravel() > GATE
    edge = np.diff(np.r_[False, light, False].astype(np.int8))
    start, end = np.flatnonzero(edge == 1), np.flatnonzero(edge == -1)
    partial = (start == 0) | (end == light.size)
    singleton = (end - start == 1) & ~partial
    valid = ~(partial | singleton)
    s, e = start[valid], end[valid]
    return Spans(s, (s + e) // 2, e, int(partial.sum()), int(singleton.sum()))


def interval_sum(values, left, right):
    """Local reductions avoid subtracting two large cumulative totals for near-zero contrasts."""
    if len(left) == 0:
        return np.empty(0, dtype=values.dtype)
    indices = np.column_stack((left, right)).ravel()
    # Complete spans have a dark step on both sides. Endpoints are valid indices.
    return np.add.reduceat(values.ravel(), indices)[::2]


def events(daylight, rain, high, low):
    s, m, e, _, _ = daylight
    u, v = high["humrel"].ravel(), low["humrel"].ravel()
    dh = u - v
    water = high["transpir"] - low["transpir"]
    gpp = high["gpp"] - low["gpp"]
    early = interval_sum(water, s, m)
    start_h = dh[s]
    full_early = interval_sum((u <= GATE) | (v <= GATE), s, m) == 0
    wet_change = interval_sum(dh, m, e) / (e - m)
    lost = (u <= GATE) & (v > GATE)
    gained = (u > GATE) & (v <= GATE)
    loss = interval_sum(lost, m, e) > 0
    gain = interval_sum(gained, m, e) > 0
    more = early > GATE
    eligible = full_early & more
    late_gpp = interval_sum(gpp, m, e)
    return dict(
        start=s,
        mid=m,
        stop=e,
        crossing=daylight.crossing,
        dry_close=(interval_sum(rain, s, e) == 0) & (np.abs(start_h) <= 0.01),
        initial_h=start_h,
        early_transpir=early,
        early_gpp=interval_sum(gpp, s, m),
        late_h=wet_change,
        late_gpp=late_gpp,
        more=more,
        early_supplied=full_early,
        eligible=eligible,
        less001=more & (wet_change < -0.001),
        less01=more & (wet_change < -0.01),
        less05=more & (wet_change < -0.05),
        less01_gpp=more & (wet_change < -0.01) & (late_gpp < 0),
        lost=loss,
        gained=gain,
        lost_after=eligible & loss,
        gained_after=eligible & gain,
        lost_after_gpp=eligible & loss & (late_gpp < 0),
    )


def describe(result):
    """Counts for every station, with and without the day-boundary and rain restrictions."""
    crossed = result["crossing"]
    all_spans = np.ones(len(crossed), dtype=bool)
    on = ("initial_h", "early_transpir", "early_gpp", "late_h", "late_gpp")
    rows = []
    for group, use in (("all", all_spans), ("dry_close", result["dry_close"])):
        for part, test in (("all", all_spans), ("within", ~crossed), ("across", crossed)):
            mask = use & test
            row = dict(group=group, boundary=part, spans=int(mask.sum()))
            row.update({k: int(v[mask].sum()) for k, v in result.items() if v.dtype == np.bool_})
            row.update({k + "_mean": float(result[k][mask].mean()) if mask.any() else None for k in on})
            rows.append(row)
    return rows


def affected_days(result, selected, cause):
    """Use only the late steps satisfying the event. A single model day is counted at most once."""
    left, right = result["mid"][selected], result["stop"][selected]
    changes = np.zeros(cause.size + 1, dtype=int)
    np.add.at(changes, left, 1)
    np.add.at(changes, right, -1)
    marked = np.cumsum(changes[:-1]).reshape(cause.shape) > 0
    return (marked & cause).any(axis=1)


def masks(sw, high, low, result):
    u, v = high["humrel"], low["humrel"]
    light = sw > GATE
    mismatch = (u > GATE) != (v > GATE)
    return dict(
        any_gate=(light & mismatch).any(axis=1),
        any_size01=(light & (np.abs(u - v) > 0.01)).any(axis=1),
        less01=affected_days(result, result["less01"], (u - v) < -0.01),
        lost_after=affected_days(result, result["lost_after"], (u <= GATE) & (v > GATE)),
    )


def contributions(groups, physical, predicted):
    """Daily GPP response error, no attribution of cause."""
    verify(np.isfinite(physical).all(), "finite daily response")
    err = None
    if predicted is not None:
        verify(predicted.shape == physical.shape and np.isfinite(predicted).all(), "hybrid response")
        err = np.abs(predicted - physical)
    rows = []
    for name, use in groups.items():
        verify(use.shape == physical.shape and use.dtype == np.bool_, "day mask")
        total = None if err is None else float(err.sum())
        rows.append(
            dict(
                event=name,
                days=len(use),
                affected=int(use.sum()),
                day_fraction=float(use.mean()),
                response_abs=float(np.abs(physical).sum()),
                response_abs_here=float(np.abs(physical[use]).sum()),
                error_abs=total,
                error_abs_here=None if err is None else float(err[use].sum()),
                error_fraction=None if not total else float(err[use].sum() / total),
            )
        )
    return rows


def first_change(a, b):
    idx = np.flatnonzero(a != b)
    return int(idx[0]) + 1 if len(idx) else None


def opening(high, low):
    """First differing index is 1-based, in model days for vcmax and half-hours otherwise."""
    verify(set(high) == set(low), "identical archive keys")
    different = [k for k in high if not np.array_equal(high[k][0], low[k][0])]
    row = dict(first_day_changed=",".join(sorted(different)) or "none")
    for name in ("vcmax", "gsmean", "transpir", "humrel", "qsurf", "gpp"):
        row["first_" + name] = first_change(high[name], low[name])
    for name in ("gpp", "transpir", "humrel"):
        change = high[name][1] - low[name][1]
        row["day2_" + name] = float(change.mean() if name == "humrel" else change.sum())
    row["day2_npp"] = float(high["obs"][1, 1] - low["obs"][1, 1])
    return row
