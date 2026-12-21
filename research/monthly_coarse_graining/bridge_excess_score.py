"""B7a time-held-out output-head scores on the frozen training-domain trajectories.

All arrays already contain the last two years and the two paired samples per
day. The light flag belongs to the next half-hour, as recorded during sampling.
The physical-input model is a diagnostic control and never enters the gate.
"""

import numpy as np

ARMS = ("base", "vc90", "vc110", "slow_minus", "slow_plus")
PREDICTORS = ("weather", "canopy", "coupled", "physical", "direct")
DAYS = 730
FLOOR_TOL = 1e-9  # g/kg, equivalent to 1e-12 kg/kg


def _numeric(value, shape, label):
    array = np.asarray(value)
    if array.shape != shape or array.dtype.kind not in "fiu" or not np.isfinite(array).all():
        raise ValueError(f"{label}: expected finite numeric values with shape {shape}")
    array = array.astype(np.float64, copy=False)
    if not np.isfinite(array).all():
        raise ValueError(f"{label}: float64 values must be finite")
    return array


def _inputs(sites, arms, target, baseline, lit, predictions):
    sites = tuple(sites)
    if not sites or any(not isinstance(s, str) or not s for s in sites) or tuple(sorted(set(sites))) != sites:
        raise ValueError("sites must be unique, nonempty strings in ascending order")
    if tuple(arms) != ARMS:
        raise ValueError("expected the five registered arms in order")
    shape = (len(sites), len(ARMS), DAYS, 2)
    target = _numeric(target, shape, "target")
    baseline = _numeric(baseline, shape, "baseline")
    if np.any(target < -FLOOR_TOL):
        raise ValueError("physical humidity is below its bound beyond the rounding tolerance")
    lit = np.asarray(lit)
    if lit.shape != shape or lit.dtype != bool or not np.all(lit == lit[:, :1]):
        raise ValueError("next-step light must be boolean and identical across each site's five arms")
    if set(predictions) != set(PREDICTORS):
        raise ValueError("expected all five registered prediction heads")
    values = {"old": baseline, "floor": np.maximum(baseline, 0.0)}
    for name in PREDICTORS:
        value = _numeric(predictions[name], shape, name)
        if np.any(value < 0):
            raise ValueError(f"{name}: negative predicted excess")
        values[name] = value
    if not np.all(values["weather"] == values["weather"][:, :1]):
        raise ValueError("weather-only predictions must have zero same-site parameter response")
    return sites, target, lit, values


def _divide(total, count):
    """NaN is internal only, representing a genuinely empty denominator."""
    return np.divide(total, count, out=np.full(np.shape(total), np.nan), where=count != 0)


def _moments(mask, fields):
    """Keep the day and sampled-half-hour axes aligned before reducing."""
    count = mask.sum(axis=(2, 3))
    result = {name: _divide(value.sum(axis=(2, 3), where=mask), count) for name, value in fields.items()}
    if any(not np.isfinite(value[count != 0]).all() for value in result.values()):
        raise ValueError("nonfinite score with a nonempty denominator")
    return count, result


def _level_moments(error, mask):
    count, result = _moments(mask, {"bias": error, "mae": abs(error), "rmse": np.square(error)})
    result["rmse"] = np.sqrt(result["rmse"])
    return count, result


def _response_moments(physical, predicted, mask):
    error = predicted - physical
    return _moments(
        mask,
        {
            "physical": physical,
            "predicted": predicted,
            "error": error,
            "physical_abs": abs(physical),
            "predicted_abs": abs(predicted),
            "error_abs": abs(error),
        },
    )


def _station_means(count, fields):
    """Weight nonempty arms equally within station, including for RMSE."""
    defined = count > 0
    arm_counts = defined.sum(axis=1)
    values = {name: _divide(value.sum(axis=1, where=defined), arm_counts) for name, value in fields.items()}
    return arm_counts, values


def _scalar(value):
    return None if np.isnan(value) else float(value)


def _summarize(count, fields):
    arm_counts, by_site = _station_means(count, fields)
    defined = arm_counts > 0
    stations = int(defined.sum())
    return dict(
        sites=len(count),
        defined_sites=stations,
        defined_rows=int(arm_counts.sum()),
        steps=int(count.sum()),
        **{name: float(value[defined].mean()) if stations else None for name, value in by_site.items()},
    )


def _rows(key, moments, arms):
    count, fields = moments
    records = []
    for i, arm in enumerate(arms):
        selected = {name: value[:, i : i + 1] for name, value in fields.items()}
        records.append(dict(**key, arm=arm, **_summarize(count[:, i : i + 1], selected)))
    records.append(dict(**key, arm="all", **_summarize(count, fields)))
    return records


def _site_rows(key, sites, level, response):
    level_count, level_fields = level
    response_count, response_fields = response
    level_arms, levels = _station_means(level_count, level_fields)
    response_arms, responses = _station_means(response_count, response_fields)
    result = []
    for i, site in enumerate(sites):
        result.append(
            dict(
                **key,
                site=site,
                level_steps=int(level_count[i].sum()),
                level_rows=int(level_arms[i]),
                level_bias=_scalar(levels["bias"][i]),
                level_mae=_scalar(levels["mae"][i]),
                level_rmse=_scalar(levels["rmse"][i]),
                response_steps=int(response_count[i].sum()),
                response_rows=int(response_arms[i]),
                response_mae=_scalar(responses["error_abs"][i]),
                physical_response_abs=_scalar(responses["physical_abs"][i]),
                predicted_response_abs=_scalar(responses["predicted_abs"][i]),
            )
        )
    return result


def _gate(sites, levels, responses):
    lev = {r["mode"]: r for r in levels if r["period"] == "lit" and r["floor"] == "all" and r["arm"] == "all"}
    res = {r["mode"]: r for r in responses if r["period"] == "lit" and r["arm"] == "all"}
    expected_level = len(sites) * len(ARMS)
    expected_response = len(sites) * (len(ARMS) - 1)
    complete = all(
        lev[mode]["defined_rows"] == expected_level and res[mode]["defined_rows"] == expected_response
        for mode in ("old", "coupled")
    )
    old_level, coupled_level = (lev[mode]["mae"] for mode in ("old", "coupled"))
    old_response, coupled_response = (res[mode]["error_abs"] for mode in ("old", "coupled"))
    level_pass = bool(complete and coupled_level < old_level)
    response_pass = bool(complete and coupled_response < old_response)
    return {
        "pass": level_pass and response_pass,
        "complete": complete,
        "level_pass": level_pass,
        "response_pass": response_pass,
        "sites": len(sites),
        "level_sites": lev["coupled"]["defined_sites"],
        "level_rows": lev["coupled"]["defined_rows"],
        "level_steps": lev["coupled"]["steps"],
        "response_sites": res["coupled"]["defined_sites"],
        "response_rows": res["coupled"]["defined_rows"],
        "response_steps": res["coupled"]["steps"],
        "expected_level_rows": expected_level,
        "expected_response_rows": expected_response,
        "old_level_mae": old_level,
        "coupled_level_mae": coupled_level,
        "old_response_mae": old_response,
        "coupled_response_mae": coupled_response,
    }


def score(seed, sites, arms, target, baseline, lit, predictions):
    """Score one seed in g/kg on 1967–1968 and apply its B7a entry criterion.

    Axes are (site, parameter arm, day, ordered pair of samples). All/lit
    responses subtract the matched base sample in both models before applying
    the period mask. Each nonempty site-arm moment has equal weight within its
    site; then each nonempty site has equal weight. Undefined group metrics
    are None. The raw target is kept for arithmetic; the floor tolerance only
    determines at/above bins. The caller combines the two seed-specific gates.
    """
    if isinstance(seed, (bool, np.bool_)) or not isinstance(seed, (int, np.integer)):
        raise ValueError("seed must be an integer")
    sites, target, lit, predictions = _inputs(sites, arms, target, baseline, lit, predictions)
    at = np.abs(target) <= FLOOR_TOL
    periods = {"all": np.ones_like(lit), "lit": lit}
    actual_response = target[:, 1:] - target[:, :1]
    levels, responses, stations = [], [], []
    for mode, value in predictions.items():
        key = dict(seed=int(seed), mode=mode, teacher_inputs=mode == "physical")
        error = value - target
        predicted_response = value[:, 1:] - value[:, :1]
        for period, mask in periods.items():
            response = _response_moments(actual_response, predicted_response, mask[:, 1:])
            responses.extend(_rows(dict(**key, period=period), response, ARMS[1:]))
            for floor, selected in (("all", mask), ("at", mask & at), ("above", mask & ~at)):
                level = _level_moments(error, selected)
                levels.extend(_rows(dict(**key, period=period, floor=floor), level, ARMS))
                if period == "lit" and floor == "all":
                    stations.extend(_site_rows(dict(**key, period=period), sites, level, response))
    return dict(levels=levels, responses=responses, sites=stations, gate=_gate(sites, levels, responses))
