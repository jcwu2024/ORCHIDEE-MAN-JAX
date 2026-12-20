"""Metrics for the frozen TRAIN-only paired temporal response protocol."""

import numpy as np

from .compact_run import OBS
from .daily_fit import FIT_ARMS
from .daily_joint import MONTH
from .shared_score import FLOOR, periods

DAYS = 2190
MONTHS = np.tile(MONTH, 6)
METRICS = (*OBS, "humrel", "qsurf", "supplied_fraction", "leaf_carbon", "lai", "veget", "available_carbon", "resource")
UNITS = (
    "gC m-2 d-1",
    "gC m-2 d-1",
    "Mg DM ha-1",
    "Mg DM ha-1",
    "gC m-2 d-1",
    "gC m-2 d-1",
    "1",
    "kg kg-1",
    "1",
    "gC m-2",
    "m2 m-2",
    "1",
    "gC m-2 d-1",
    "1",
)
AUX_FLOOR = (0.05, 0.001, 0.05, 1.0, 0.1, 0.01, 0.1, 0.05)
THRESHOLDS = (0.005, 0.01, 0.02)
WINDOW = 30
PERSIST = 30
GROUPS = (*FIT_ARMS[1:], "all_perturbations")
EXAMPLES = ("189.0-093.0", "281.0-103.0", "223.0-089.0")


def rms(a, axis):
    return np.sqrt(np.mean(np.square(a), axis=axis))


def scale(base):
    """Established observation scale, plus daily RMS for inlet/auxiliary fields."""
    if base.shape != (DAYS, len(METRICS)):
        raise ValueError("six noleap years of physical base")
    archive = np.maximum([rms(v, 0) for v in periods(base[:, : len(OBS)])], FLOOR)
    auxiliary = np.maximum(rms(base[:, len(OBS) :], 0), AUX_FLOOR)
    return np.r_[archive, auxiliary]


def paired(physical, hybrid, scales):
    """Return normalized response error, Teacher response, hybrid response and base error.

    Input arrays use [site, arm, day, metric] with base on arm 0;
    scales use [site, metric]. Returned responses omit the base arm.
    """
    if physical.shape != hybrid.shape or physical.shape[:2] != (len(scales), len(FIT_ARMS)):
        raise ValueError("matched site and arm arrays required")
    if scales.shape != (len(physical), physical.shape[-1]) or not np.all(scales > 0):
        raise ValueError("positive site-by-metric scales required")
    denominator = scales[:, None, None, :]
    ref = (physical[:, 1:] - physical[:, :1]) / denominator
    pred = (hybrid[:, 1:] - hybrid[:, :1]) / denominator
    return pred - ref, ref, pred, (hybrid[:, 0] - physical[:, 0]) / scales[:, None, :]


def rainfall_seasons(rain):
    """Site-relative lower/upper four climatological rainfall months."""
    rain = np.asarray(rain)
    if rain.shape != (DAYS,) or not np.all(np.isfinite(rain) & (rain >= 0)):
        raise ValueError("nonnegative daily forcing rain")
    means = np.array([rain[MONTHS == month].mean() for month in range(12)])
    order = np.argsort(means, kind="stable")
    mask = np.where(np.isin(MONTHS, order[:4]), -1, np.where(np.isin(MONTHS, order[-4:]), 1, 0))
    return means, mask


def trailing_rms(a, window=WINDOW):
    """Complete trailing RMS windows on the penultimate (day) axis."""
    if window < 1 or a.shape[-2] < window:
        raise ValueError("window outside trajectory")
    square = np.square(a)
    leading = np.zeros((*square.shape[:-2], 1, square.shape[-1]), dtype=np.float64)
    sums = np.concatenate((leading, square.cumsum(-2)), axis=-2)
    rolling = np.sqrt(np.maximum(0, sums[..., window:, :] - sums[..., :-window, :]) / window)
    missing = np.full((*square.shape[:-2], window - 1, square.shape[-1]), np.nan)
    return np.concatenate((missing, rolling), axis=-2)


def persistent_onset(rolling, threshold, persist=PERSIST):
    """1-indexed first error-window endpoint and confirmation; None if right-censored."""
    if rolling.ndim != 1 or persist < 1:
        raise ValueError("single rolling trajectory required")
    active = np.asarray(rolling) > threshold
    streak = (
        np.convolve(active.astype(np.int64), np.ones(persist, dtype=np.int64), "valid")
        if len(active) >= persist
        else []
    )
    hits = np.flatnonzero(np.asarray(streak) == persist)
    if hits.size == 0:
        return None, None
    first = int(hits[0] + 1)
    return first, first + persist - 1


def cohort_values(values):
    """Group-specific values first average four perturbation arms within each site.

    Inputs use [site, perturbation, ...]. Output uses [group, site, ...].
    """
    if values.shape[1] != len(FIT_ARMS) - 1:
        raise ValueError("four fixed perturbations required")
    return np.concatenate((np.moveaxis(values, 1, 0), values.mean(1)[None]), axis=0)


def site_quantiles(values):
    """Return [group, statistic, ...] after equal-site aggregation."""
    quantiles = np.quantile(values, [0.25, 0.5, 0.75], axis=1)
    return np.stack((values.mean(axis=1), quantiles[0], quantiles[1], quantiles[2]), axis=1)


def daily_cohort(error, truth, base_error):
    """Daily absolute normalized magnitude, signed error, and trailing RMS summaries."""
    rolling_error, rolling_truth = trailing_rms(error), trailing_rms(truth)
    result = {
        "response_error_abs": site_quantiles(cohort_values(np.abs(error))),
        "response_error_signed": site_quantiles(cohort_values(error)),
        "teacher_response_abs": site_quantiles(cohort_values(np.abs(truth))),
        "base_error_abs": site_quantiles(np.abs(base_error)[None])[0],
        "base_error_signed": site_quantiles(base_error[None])[0],
    }
    for k, a in (("response_error_rms30", rolling_error), ("teacher_response_rms30", rolling_truth)):
        result[k] = site_quantiles(cohort_values(a))
    return result, rolling_error, rolling_truth


def onset_rows(sites, error30, truth30):
    rows = []
    for s, site in enumerate(sites):
        for a, arm in enumerate(FIT_ARMS[1:]):
            for m, metric in enumerate(METRICS):
                e, t = error30[s, a, :, m], truth30[s, a, :, m]
                valid = np.isfinite(e)
                for cutoff in THRESHOLDS:
                    onset, confirmation = persistent_onset(e, cutoff)
                    signal_onset, signal_confirmation = persistent_onset(t, cutoff)
                    rows.append(
                        dict(
                            site=site,
                            arm=arm,
                            metric=metric,
                            threshold=cutoff,
                            error_onset=onset,
                            error_confirmation=confirmation,
                            error_censored=onset is None,
                            teacher_onset=signal_onset,
                            teacher_confirmation=signal_confirmation,
                            teacher_censored=signal_onset is None,
                            teacher_signal_at_error_onset=None if onset is None else float(t[onset - 1]),
                            error_at_onset=None if onset is None else float(e[onset - 1]),
                            error_onset_with_signal=None if onset is None else bool(t[onset - 1] > cutoff),
                            error_windows=int(np.sum(e > cutoff)),
                            informative_windows=int(np.sum(t > cutoff)),
                            joint_windows=int(np.sum((t > cutoff) & (e > cutoff))),
                            complete_windows=int(valid.sum()),
                        )
                    )
    return rows


def onset_cohort(rows):
    """Censoring is explicit: omit censored from onset day quantiles and give their count."""
    output = []
    for threshold in THRESHOLDS:
        for metric in METRICS:
            for group in GROUPS:
                data = [
                    r
                    for r in rows
                    if r["threshold"] == threshold
                    and r["metric"] == metric
                    and (group == "all_perturbations" or r["arm"] == group)
                ]
                for key in ("error", "teacher"):
                    dates = [r[key + "_onset"] for r in data if not r[key + "_censored"]]
                    output.append(
                        dict(
                            threshold=threshold,
                            metric=metric,
                            group=group,
                            quantity=key,
                            pairs=len(data),
                            observed=len(dates),
                            censored=len(data) - len(dates),
                            q25=None if not dates else float(np.quantile(dates, 0.25)),
                            median=None if not dates else float(np.median(dates)),
                            q75=None if not dates else float(np.quantile(dates, 0.75)),
                            error_onsets_with_teacher_signal=sum(r["error_onset_with_signal"] is True for r in data),
                        )
                    )
    return output


def period_select(seasons):
    """Boolean [site, day] windows; season membership is site-specific."""
    n = len(seasons)
    day = np.arange(DAYS)
    for end in (1, 7, 30, 90, 365):
        yield "prefix", str(end), np.broadcast_to(day < end, (n, DAYS))
    for month in range(72):
        use = (day // 365 == month // 12) & (MONTHS == month % 12)
        yield "month", f"{1963 + month // 12}-{month % 12 + 1:02}", np.broadcast_to(use, (n, DAYS))
    for year in range(6):
        yield "year", str(1963 + year), np.broadcast_to(day // 365 == year, (n, DAYS))
    yield "season", "dry", seasons < 0
    yield "season", "wet", seasons > 0
    yield "all", "1963-1968", np.ones((n, DAYS), dtype=bool)


def reduce_period(a, mask, *, square):
    values = np.square(a) if square else a
    # Here each site can have a different set of calendar days.
    n = mask.sum(axis=1)
    use = mask[:, None, :, None]
    mean = np.where(use, values, 0).sum(2) / n[:, None, None]
    return np.sqrt(mean) if square else mean


def period_rows(error, truth, pred, base_error, seasons):
    rows = []
    for period, name, mask in period_select(seasons):
        site_stats = {}
        for label, a, square in (
            ("error_rms", error, True),
            ("teacher_rms", truth, True),
            ("hybrid_rms", pred, True),
            ("error_signed", error, False),
            ("teacher_signed", truth, False),
            ("hybrid_signed", pred, False),
        ):
            site_stats[label] = site_quantiles(cohort_values(reduce_period(a, mask, square=square)))
        for label, square in (("base_error_rms", True), ("base_error_signed", False)):
            b = reduce_period(base_error[:, None], mask, square=square)
            site_stats[label] = site_quantiles(b[:, 0][None])
        for g, group in enumerate(GROUPS):
            for j, metric in enumerate(METRICS):
                row = dict(
                    period=period,
                    name=name,
                    group=group,
                    metric=metric,
                    sites=len(error),
                    days_min=int(mask.sum(1).min()),
                    days_max=int(mask.sum(1).max()),
                )
                for label, v in site_stats.items():
                    summary = v[0 if label.startswith("base_") else g, :, j]
                    row.update(
                        {
                            label + "_" + k: float(x)
                            for k, x in zip(("mean", "q25", "median", "q75"), summary, strict=True)
                        }
                    )
                rows.append(row)
    return rows
