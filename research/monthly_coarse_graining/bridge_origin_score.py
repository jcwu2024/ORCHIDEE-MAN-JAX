"""Paired annual and finite parameter-response scores for the frozen D1 protocol."""

import numpy as np

from . import bridge_cold_results, response_choices, shared_score
from .bridge_cold_native import SITES
from .delivery_capture import verify

FIELDS = bridge_cold_results.FIELDS
STOCKS = ("AGB", "BGB")
FIRST, LAST = 1986, 2010


def annual(obs):
    """Return year-end AGB/BGB and calendar-year GPP/NPP from six daily observations."""
    a = np.asarray(obs)
    verify(
        a.ndim == 2 and a.shape[1] == 6 and len(a) > 0 and len(a) % 365 == 0 and np.isfinite(a).all(),
        "whole noleap years and six finite observations",
    )
    years = a.reshape(-1, 365, 6)
    return np.column_stack((years[:, -1, 2:4], years[:, :, :2].sum(axis=1)))


def trajectory(obs, reference, start):
    """Compute the fixed 1986–2010 scores against the matched physical start."""
    verify(start in (1961, 1963), "expected 1961 or 1963 start")
    y, x = annual(obs), annual(reference)
    verify(len(y) == len(x) == LAST + 1 - start, "complete trajectory through 2010")
    result = bridge_cold_results.window(y[FIRST - start :], x[FIRST - start :])
    verify(np.isfinite(list(result.values())).all(), "finite annual scores")
    first_error = dict(zip(FIELDS, (y[1] - x[1]).tolist(), strict=True)) if start == 1961 else None
    if first_error is not None:
        verify(np.isfinite(list(first_error.values())).all(), "finite 1962 errors")
    return dict(
        start=int(start),
        first=FIRST,
        last=LAST,
        years=LAST + 1 - FIRST,
        **result,
        **{k + "_last_abs": abs(result[k + "_last"]) for k in FIELDS},
        error_1962=first_error,
    )


def verdict(cold, warm):
    """Apply the fixed three-station D1 strict-entry criterion for both stocks."""
    verify(set(cold) <= set(SITES) and set(warm) <= set(SITES), "fixed D1 site roster")
    available = {}
    for name, group in (("cold", cold), ("warm", warm)):
        available[name] = {s: group[s] for s in SITES if group.get(s) is not None}
        for row in available[name].values():
            verify(
                row["start"] == 1961 and row["first"] == FIRST and row["last"] == LAST and row["years"] == 25,
                "1961-start D1 scores required",
            )
            for stock in STOCKS:
                mae, last = row[stock + "_mae"], row[stock + "_last"]
                verify(np.isfinite([mae, last]).all() and mae >= 0.0, "finite stock errors")
    c, w = available["cold"], available["warm"]
    common = [s for s in SITES if s in c and s in w]
    complete = len(common) == len(SITES)

    def mean(group, key, *, absolute=False):
        if len(group) != len(SITES):
            return None
        values = [r[key] for r in group.values()]
        return float(np.mean(np.abs(values) if absolute else values))

    fields = {}
    for stock in STOCKS:
        mae, last = stock + "_mae", stock + "_last"
        cmae, wmae = mean(c, mae), mean(w, mae)
        cend, wend = mean(c, last, absolute=True), mean(w, last, absolute=True)
        improved = [s for s in common if c[s][mae] < w[s][mae]]
        fields[stock] = dict(
            cold_mae=cmae,
            warm_mae=wmae,
            cold_last_abs_mean=cend,
            warm_last_abs_mean=wend,
            improved_sites=improved,
            passed=bool(complete and cmae < wmae and cend <= wend and len(improved) >= 2),
        )
    return dict(
        passed=bool(complete and all(r["passed"] for r in fields.values())),
        complete=complete,
        planned=len(SITES),
        cold_complete=len(c),
        warm_complete=len(w),
        paired_complete=len(common),
        missing={name: [s for s in SITES if s not in group] for name, group in available.items()},
        fields=fields,
    )


def response(physical, candidate):
    """Use the original three-choice and A/D metrics on the 1961–1966 windows."""
    import jax

    arms = response_choices.ARMS
    verify(set(physical) == set(candidate) == set(arms), "complete matched three-arm response")
    physical = {k: np.asarray(physical[k]) for k in arms}
    candidate = {k: np.asarray(candidate[k]) for k in arms}
    with jax.enable_x64(True):
        fit, later = response_choices.observations(physical)
        forecast, _ = response_choices.observations(candidate)
        choices, terms = response_choices.evaluate(fit, later, forecast)
    return dict(choices=choices, terms=terms, score=shared_score.score(physical, candidate))
