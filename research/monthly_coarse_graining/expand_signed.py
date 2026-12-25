"""Independent NumPy carbon ledger for D5-shaped consecutive training labels."""

import numpy as np


def _finite(value, shape):
    x = np.asarray(value, dtype=np.float64)
    if x.shape != shape or not np.isfinite(x).all():
        raise ValueError(f"expected finite array {shape}, got {x.shape}")
    return x


def _parts(old, air, soil, weights, slope):
    """Reconstruct demand before any floor credit, using 48 clipped rates."""
    air = _finite(air, (len(old), 48))
    soil = _finite(soil, (len(old), 48, 11))
    weights = _finite(weights, (11,))
    below = soil @ weights
    factors = [np.maximum(1 + float(slope) * (t - 273.15), 0).mean(1) for t in (air, below)]
    rates = np.array([0.00235, 0.000119, 0.000119, 0, 0, 0.00167, 0.000119, 0.000119, 0.000119, 0.000119, 0, 0])
    parts = old * rates * factors[0][:, None]
    parts[:, [2, 5]] = old[:, [2, 5]] * rates[[2, 5]] * factors[1][:, None]
    lai = old[:, 0] * 0.0153
    parts[:, 0] = np.where(lai > 1e-8, 0.00235 * factors[0] * (0.3 * lai + 1.4 * (1 - np.exp(-0.5 * lai))) / 0.0153, 0)
    return parts


def audit(fields, entry, residence, *, air=None, slope=None, weights=None):
    """Use the prescribed seed at k=0 or the preceding 21-value end stock.

    Pass all three weather arguments to independently verify draw and floor
    credits. Otherwise use reported available carbon for the allocation test.
    """
    clock = np.asarray(fields["clock"])
    n = len(clock)
    if clock.ndim != 1 or not n or clock[0] < 48 or clock[0] % 48 or not np.all(np.diff(clock) == 48):
        raise ValueError("non-contiguous daily clock")
    residence = float(residence)
    if not np.isfinite(residence) or residence <= 1 / 365:
        raise ValueError("residence")
    state = _finite(fields["carbon"], (n, 21))
    old = np.vstack((_finite(entry, (21,)), state[:-1]))
    stock = old[:, :12]
    end = state[:, :12]
    gpp, npp, agb, bgb, maint, growth = _finite(fields["obs"], (n, 6)).T
    resource = _finite(fields["carbon.resource"], (n,))
    available = _finite(fields["carbon.available_carbon"], (n,))
    sub = _finite(fields["gpp"], (n, 48))
    residuals = {}
    failures = {}

    def check(name, error):
        values = np.abs(error)
        if values.ndim == 2:
            values = values.max(axis=1)
        if not np.isfinite(values).all():
            raise ValueError("nonfinite " + name)
        residuals[name] = float(values.max())
        bad = np.flatnonzero(values >= 1e-8)
        if bad.size:
            failures[name] = int(clock[bad[0]])

    def event(mask):
        rows = np.flatnonzero(mask)
        return dict(days=int(rows.size), first_clock=int(clock[rows[0]]) if rows.size else None)

    check("subdaily", sub.sum(1) - gpp)
    check("npp", gpp - maint - growth - npp)
    check("live", (end - stock).sum(1) - npp + fields["carbon.death"] + fields["carbon.turnover"])
    check("agb", 0.02 * end[:, [0, 1, 3, 8, 10, 9, 11]].sum(1) - agb)
    check("bgb", 0.02 * end[:, [2, 4, 5]].sum(1) - bgb)
    if clock[0] == 48:
        check("establishment", fields["obs"][:1, [0, 1, 4, 5]])

    positive = gpp > 0
    negative = gpp < 0
    check("nonpositive_available", np.where(positive, 0, available))
    survival = 1 - 1 / (365 * residence)
    check("nonpositive_reserve", np.where(positive, 0, end[:, 7] - survival * (stock[:, 7] + npp)))
    full = air is not None or slope is not None or weights is not None
    if full:
        parts = _parts(stock, air, fields["stempdiag"], weights, slope)
        if clock[0] == 48:
            parts[0] = 0
        demand = parts.sum(1)
        cost = np.minimum(demand, 0.8 * gpp)
        available = np.where(positive, gpp - cost, 0)
        check("available", available - fields["carbon.available_carbon"])
        pump = np.where(positive, demand - cost, 0)
        draw = parts * (pump / np.where(demand > 0, demand, 1))[:, None]
        draw[~positive, 7] = demand[~positive] - gpp[~positive]

    # stomate_alloc:739 precedes the high-LAI transfer of leaf to sapwood.
    light = np.maximum(0.1, np.exp(-0.5 * 0.0153 * stock[:, 0]))
    sap = 1.05 * resource / (2 * light + resource)
    initial = np.maximum(0.15, 1.05 * light / (light + 2 * resource))
    foliage = np.clip(1 - initial - sap, 0.2, 0.5)
    root = 0.975 * (1 - foliage - sap) * available
    check("growth", 0.28 * (available - np.minimum(root, 0)) - growth)
    report = dict(
        days=n,
        first_clock=int(clock[0]),
        last_clock=int(clock[-1]),
        negative_half_hours=int((sub < 0).sum()),
        negative_gpp=event(negative),
        minimum_gpp=float(gpp.min()),
        negative_root=event(root < 0),
        negative_root_gC=float(np.minimum(root, 0).sum()),
        minimum_root_gC=float(root.min()),
        full_demand=full,
        invalid=event(~np.asarray(fields["carbon.valid"], bool)),
        max_abs=residuals,
        first_failure_clock=failures,
    )
    if full:
        prior = stock - draw
        prior[:, 5] += np.where(root > 0, 0.72 * root, root)
        # With positive forcing and validated PFT14 rates the proportional
        # tissue debit cannot empty another organ. Reject any such exception.
        if np.any(np.delete(prior, 5, axis=1)[positive] < 0):
            raise ValueError("unresolved non-root overdraft during positive allocation")
        credit = np.where(prior < 0, 1e-8 - prior, 0)
        check("maintenance", demand - credit.sum(1) - maint)
        retained = (prior + credit) * survival
        # Fresh foliage dilutes the youngest cohort before its mortality.
        fresh = np.where(0.0153 * stock[:, 0] > 12, 0, 0.72 * 0.975 * foliage * available)
        masses = old[:, 17:] * prior[:, :1]
        masses[:, 0] += fresh
        ages = old[:, 13:17].copy()
        active = (fresh > 0) & (masses[:, 0] > 0)
        ages[active, 0] *= (masses[active, 0] - fresh[active]) / masses[active, 0]
        fractions = masses / (prior[:, :1] + credit[:, :1] + fresh[:, None])
        risk = fractions * np.where(ages > 365, np.minimum(0.99, (ages / 730) ** 4 / 730), 0)
        check("root", retained[:, 5] * (1 - risk).prod(1) - end[:, 5])
        check("reserve", retained[:, 7] - end[:, 7])
        report.update(
            root_floor=event(credit[:, 5] > 0),
            root_credit_gC=float(credit[:, 5].sum()),
            reserve_floor=event(credit[:, 7] > 0),
            reserve_credit_gC=float(credit[:, 7].sum()),
            negative_day_reserve_debit_gC=float(draw[negative, 7].sum()),
            negative_day_credit_gC=float(credit[negative, 7].sum()),
        )
    report["closed"] = not failures
    return report
