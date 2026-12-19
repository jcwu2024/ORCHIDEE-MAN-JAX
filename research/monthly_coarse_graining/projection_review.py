"""Independent, read-only six-year review of the frozen train/validation forecasts.

evaluate() returns JSON-compatible provenance, the original protocol summary,
per-site statuses/arm receipts/scores, and additional base diagnostics:
* base.rms_in_sigma and rms_by_channel use the first 1095 days and the
  nominal observation scales of the physical base.
* base.six_year has cumulative flux and final-stock errors, including signed
  difference/percent and their magnitudes.
* base.zeros counts exact GPP zeros; base.gpp_daily includes signed mean bias,
  absolute daily error relative to physical cumulative GPP, and fractions of
  absolute daily error on missed, false, and mutually nonzero days.
* base_summary summarizes all successful base arms, including a base at an
  incompletely forecast site. Its denominators and site list are explicit.
Formal A/D statistics use only complete sites, as in shared_score.summary.
"""

from pathlib import Path
from time import perf_counter, process_time

import numpy as np
import psutil

from . import daily_assess, daily_inverse, shared_data, shared_score, shared_transfer, spatial_evidence
from .compact_run import OBS
from .daily_labels import ARMS
from .daily_run import summarize as daily_total
from .delivery_capture import verify
from .fit_water import scripts

DAYS = 2190
CALIBRATION_DAYS = 1095
ZERO_KEYS = ("physical_zeros", "predicted_zeros", "missed_zeros", "false_zeros", "true_zeros")


def ratio(numerator, denominator):
    return float(numerator / denominator) if denominator else None


def rms(values):
    return float(np.sqrt(np.mean(np.square(values))))


def statistics(values):
    """Summarize a mapping of site -> value; undefined values remain excluded from the denominator."""
    used = {site: value for site, value in values.items() if value is not None}
    if not used:
        return dict(n=0, mean=None, median=None, maximum=None, minimum=None, max_site=None, min_site=None)
    upper, lower = max(used, key=used.get), min(used, key=used.get)
    return dict(
        n=len(used),
        mean=float(np.mean(list(used.values()))),
        median=float(np.median(list(used.values()))),
        maximum=used[upper],
        minimum=used[lower],
        max_site=upper,
        min_site=lower,
    )


def base_metrics(physical, prediction, six_year):
    """Augment existing six-year metrics with independent nominal-observation and daily GPP errors."""
    verify(physical.shape == prediction.shape == (DAYS, len(OBS)), "six-year observations")
    truth = shared_transfer.project(physical[:CALIBRATION_DAYS])
    sigma = daily_inverse.normalize(truth)
    forecast = shared_transfer.project(prediction[:CALIBRATION_DAYS])
    verify(truth.shape == sigma.shape == forecast.shape == (78,) and np.all(sigma > 0), "nominal observations")
    residual = (forecast - truth) / sigma
    yearly = residual.reshape(3, 26)
    channels = (yearly[:, :12], yearly[:, 12:24], yearly[:, 24], yearly[:, 25])
    errors = {
        name: dict(
            **metric,
            absolute_difference=abs(metric["difference"]),
            absolute_percent=None if metric["percent"] is None else abs(metric["percent"]),
        )
        for name, metric in six_year["metrics"].items()
    }
    zeros = {k: six_year[k] for k in ZERO_KEYS if k != "true_zeros"}
    zeros["true_zeros"] = zeros["physical_zeros"] - zeros["missed_zeros"]
    x, y = physical[:, 0], prediction[:, 0]
    e = y - x
    absolute = abs(e)
    total = float(absolute.sum())
    missed, false = (x == 0) & (y != 0), (x != 0) & (y == 0)
    both_nonzero = (x != 0) & (y != 0)
    components = [float(absolute[m].sum()) for m in (missed, false, both_nonzero)]
    np.testing.assert_allclose(sum(components), total, rtol=1e-12, atol=1e-10)
    return dict(
        rms_in_sigma=rms(residual),
        rms_by_channel={k: rms(a) for k, a in zip(daily_inverse.CHANNELS, channels, strict=True)},
        six_year=errors,
        zeros=zeros,
        gpp_daily=dict(
            absolute_sum=total,
            mean_absolute=float(absolute.mean()),
            mean_bias=float(e.mean()),
            abs_fraction_of_physical_sum=ratio(total, float(x.sum())),
            missed_zero_abs_fraction=ratio(components[0], total),
            false_zero_abs_fraction=ratio(components[1], total),
            both_nonzero_abs_fraction=ratio(components[2], total),
        ),
    )


def summarize_base(sites):
    """Every successful base contributes one site, with explicit handling of unavailable bases."""
    bases = {s: r["base"] for s, r in sites.items() if "base" in r}
    n = len(bases)
    summary = dict(
        planned=len(sites),
        available=n,
        complete=sum(r["status"] == "ok" for r in sites.values()),
        site_ids=list(bases),
        zeros={k: sum(b["zeros"][k] for b in bases.values()) for k in ZERO_KEYS},
        daily_count=n * DAYS,
    )
    if bases:
        summary.update(
            rms_in_sigma=statistics({s: b["rms_in_sigma"] for s, b in bases.items()}),
            rms_by_channel={
                ch: statistics({s: b["rms_by_channel"][ch] for s, b in bases.items()}) for ch in daily_inverse.CHANNELS
            },
            six_year={
                v: {
                    k: statistics({s: b["six_year"][v][k] for s, b in bases.items()})
                    for k in ("difference", "absolute_difference", "percent", "absolute_percent")
                }
                for v in OBS
            },
            gpp_daily={
                k: statistics({s: b["gpp_daily"][k] for s, b in bases.items()})
                for k in next(iter(bases.values()))["gpp_daily"]
            },
        )
    return summary


def evaluate_site(panel, folder, row, entry, physics, group):
    site = row["site"]
    if row["status"] != "admitted":
        verify(entry == dict(status="physical_" + row["status"], reason=row["reason"]), f"physical status: {site}")
        return entry
    label, params, clock = spatial_evidence.physical_metadata(panel, row, physics)
    verify(tuple(entry["arms"]) == tuple(row["arms"]), f"forecast arm order: {site}")
    verify(label["caller"] == scripts(("panel_labels",)), f"label caller: {site}")
    verify(clock.shape == (DAYS,) and clock[0] == 35088 and clock[-1] == 140160, f"calendar: {site}")
    expected_panel = dict(
        selection=shared_data.SELECTION,
        group=group,
        admission=row["case_receipt"],
        arms=list(row["arms"]),
    )
    verify(label["panel"] == expected_panel, f"physical panel provenance: {site}")
    physical, predicted, receipts = {}, {}, {}
    result = dict(status=entry["status"], arms=receipts)
    for arm, expected in row["arms"].items():
        old, fore = label["arms"][arm], entry["arms"][arm]
        actual = params * np.asarray(ARMS[arm])
        verify(old["sha"] == expected and old["last_clock"] == int(clock[-1]), f"physical receipt: {site}/{arm}")
        np.testing.assert_array_equal(old["multipliers"], ARMS[arm])
        np.testing.assert_array_equal(old["parameters"], actual)
        ref = spatial_evidence.read_arrays(panel / "labels" / site / f"{arm}.npz", expected, clock)
        physical[arm] = ref
        daily_file = folder / site / f"{arm}.npz"
        final_file = folder / site / f"{arm}-end.npz"
        if fore["status"] == "failed":
            verify(
                bool(fore["reason"]) and not daily_file.exists() and not final_file.exists(),
                f"failed arm: {site}/{arm}",
            )
            receipts[arm] = dict(status="failed", reason=fore["reason"])
            continue
        verify(fore["status"] == "ok" and fore["last_clock"] == int(clock[-1]), f"forecast receipt: {site}/{arm}")
        np.testing.assert_array_equal(fore["parameters"], actual)
        prediction = spatial_evidence.read_arrays(daily_file, fore["daily"], clock)
        verify(spatial_evidence.digest(final_file) == fore["final"], f"forecast final SHA: {site}/{arm}")
        with np.load(final_file, allow_pickle=False) as end:
            verify(
                end["column.clock"].shape == () and int(end["column.clock"]) == int(clock[-1]), "forecast final clock"
            )
        diagnostics = daily_assess.scores(ref, prediction, (CALIBRATION_DAYS,))
        verify(spatial_evidence.close(diagnostics, fore["diagnostics"]), f"daily diagnostics: {site}/{arm}")
        verify(spatial_evidence.close(daily_total(prediction), fore["total"]), f"forecast total: {site}/{arm}")
        verify(
            fore["zero_days"] == diagnostics["periods"]["all"]["predicted_zeros"], f"forecast zero count: {site}/{arm}"
        )
        predicted[arm] = prediction
        receipts[arm] = dict(status="ok", daily=fore["daily"], final=fore["final"])
        if arm == "base":
            result["base"] = base_metrics(ref, prediction, diagnostics["periods"]["all"])
    complete = len(predicted) == len(row["arms"])
    verify(entry["status"] == ("ok" if complete else "model_failed"), f"site status: {site}")
    if complete:
        score = shared_score.score(physical, predicted)
        verify(spatial_evidence.close(score, entry["score"]), f"site score: {site}")
        result["score"] = score
    else:
        verify("score" not in entry, f"unexpected complete-site score: {site}")
    return result


def evaluate(panel: Path, folder: Path, group: str, candidate: dict) -> dict:
    """Return a checked report; only the original full train/validation partitions are readable.

    Caller supplies the expected evaluator/checkpoint fingerprint after independently checking
    training provenance. This function never restores a network, case arrays or runs any model.
    """
    verify(group in ("train", "validation"), "projection review is restricted to train/validation")
    verify(isinstance(candidate, dict) and candidate, "independent expected candidate fingerprint")
    start_wall, start_cpu = perf_counter(), process_time()
    panel, folder = Path(panel), Path(folder)
    report, report_sha = spatial_evidence.report(folder, group, "projection_review", {})
    verify(report["candidate"] == candidate and report["freeze"] is None, "candidate fingerprint")
    verify(report["roster"]["prefix"] is None, "full cohort only")
    roster = shared_data.roster(panel, group)
    expected_sites = 32 if group == "train" else 8
    verify(roster == report["roster"] and len(roster["rows"]) == expected_sites, "physical cohort and order")
    rows = {
        row["site"]: evaluate_site(panel, folder, row, report["sites"][row["site"]], report["physics"], group)
        for row in roster["rows"]
    }
    summary = shared_score.summary(rows)
    verify(spatial_evidence.close(summary, report["summary"]), "recomputed original summary")
    return dict(
        format=1,
        group=group,
        candidate=candidate,
        report_sha256=report_sha,
        selection_sha256=roster["selection"],
        roster=roster,
        summary=summary,
        base_summary=summarize_base(rows),
        sites=rows,
        forecast_cost={k: report[k] for k in ("cpu_s", "wall_s", "peak_mib")},
        review=dict(
            cpu_s=process_time() - start_cpu,
            wall_s=perf_counter() - start_wall,
            cpu=psutil.Process().cpu_affinity(),
            reader_sha256=spatial_evidence.digest(Path(__file__)),
        ),
    )
