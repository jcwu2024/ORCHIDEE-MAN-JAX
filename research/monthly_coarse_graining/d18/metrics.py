"""Sufficient statistics at native day, year-end and five-year resolutions."""

import numpy as np

from ..d17.split import require

SITES = ("097.0-101.0", "261.0-097.0", "115.0-109.0", "117.0-107.0", "325.0-103.0", "309.0-089.0")
DAYS = (31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31)
OBS = ("GPP", "NPP", "AGB", "BGB", "maint", "resp_growth")
EXTRA = (
    "LAI",
    "leaf",
    "supply",
    "limited_hours",
    "qsurf",
    "growth",
    "root_temp",
    "surface",
    "wet",
    "bare",
    "transpiration",
    "runoff",
    "drainage",
    "store",
    "swe",
    "active_hours",
    "evap3",
)
LAYERS = {"moisture": 11, "temperature": 32, "roots": 11, "uptake": 11}
SCALAR = OBS + EXTRA
COLUMNS = SCALAR + tuple(f"{name}{i + 1:02}" for name, n in LAYERS.items() for i in range(n))
SUMS = {"GPP", "NPP", "maint", "resp_growth", "transpiration", "wet", "bare", "evap3", "runoff", "drainage"}
STOCK = ("AGB", "BGB")
ORDER = ("n", "mean_ref", "M2_ref", "sum_error", "sum_abs_error", "sse")


def moments(pred, ref):
    p, r = np.asarray(pred, float), np.asarray(ref, float)
    require(
        p.shape == r.shape and len(p) > 0 and np.isfinite(p).all() and np.isfinite(r).all(), "nonfinite/unaligned data"
    )
    d = p - r
    avg = r.mean(0)
    return np.stack(
        [np.full_like(avg, len(p)), avg, ((r - avg) ** 2).sum(0), d.sum(0), np.abs(d).sum(0), (d * d).sum(0)], axis=-1
    )


def summary(parts):
    x = np.asarray(parts, float)
    n = x[..., 0].sum(0)
    require(np.all(n > 0), "empty group")
    mean = (x[..., 0] * x[..., 1]).sum(0) / n
    sst = (x[..., 2] + x[..., 0] * (x[..., 1] - mean) ** 2).sum(0)
    se, abs_err, sse = np.moveaxis(x[..., 3:].sum(0), -1, 0)
    # Undefined R2 for a constant reference, including singleton end years.
    floor = (16 * np.finfo(float).eps * np.maximum(abs(mean), 1.0)) ** 2 * n
    ratio = np.divide(sse, sst, out=np.full_like(mean, np.nan), where=sst > floor)
    return np.stack((n, mean, se / n, abs_err / n, np.sqrt(sse / n), 1 - ratio), axis=-1)


def aggregates(x, lengths):
    require(len(x) == sum(lengths) and x.shape[1] == len(COLUMNS), "calendar")
    a = np.add.reduceat(x[:, : len(SCALAR)], np.cumsum([0, *lengths[:-1]]), axis=0)
    for j, name in enumerate(SCALAR):
        if name in STOCK:
            a[:, j] = x[np.cumsum(lengths) - 1, j]
        elif name not in SUMS:
            a[:, j] /= lengths
    return a


def changes(endpoints, start):
    """Each path provides its own real start. No inter-window stock jump enters a change."""
    x = np.concatenate((np.asarray(start)[None], np.asarray(endpoints)))
    require(x.shape == (6, 2) and np.isfinite(x).all(), "five year endpoints")
    return np.diff(x, axis=0), x[-1] - x[0]


def score(pred, ref, p0, r0, detail=False):
    require(pred.shape == ref.shape == (1825, len(COLUMNS)), "five-year daily profiles")
    daily = np.stack([moments(p, r) for p, r in zip(np.split(pred, 5), np.split(ref, 5), strict=True)])
    years = np.stack([aggregates(x, [365] * 5) for x in (pred, ref)])
    changes_y, changes5 = zip(
        *(changes(y[:, 2:4], origin) for y, origin in zip(years, (p0, r0), strict=True)), strict=True
    )
    out = dict(daily=daily, years=years, origin=np.stack((p0, r0)), delta=np.stack(changes_y), net=np.stack(changes5))
    out["dawn"] = np.stack([moments(pred[:k], ref[:k]) for k in (1, 30)])
    if detail:
        out["months"] = np.stack([aggregates(x, DAYS * 5) for x in (pred, ref)])
    return out
