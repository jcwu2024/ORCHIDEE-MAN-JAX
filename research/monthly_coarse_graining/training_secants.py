"""Compare independent finite interventions on the seven supplemented training sites.

Evaluation uses the original observation windows and public predictor entry
points. Only the first eight training-site receipts (including their source
failure) are admitted; additional training-roster metadata can describe a fit.
"""

import argparse
import json
import os
from pathlib import Path
from time import perf_counter, process_time

import numpy as np

from . import compact_package as package
from . import daily_fit as fit
from . import independent_response as independent
from . import panel_directions as extra
from . import shared_assess as assess
from . import shared_data as shared
from . import shared_score as scores
from .compact_run import OBS, PARAMS
from .daily_labels import ARMS
from .delivery_capture import sha, verify
from .fit_horizon import write
from .fit_water import identity, scripts
from .memory_inputs import runtime

SOURCES = ("training_secants", "independent_response", "daily_inverse", "panel_directions")
SIGN_THRESHOLD = 0.01


def training_entries(train, inventory):
    """Restrict the original direction inventory to its frozen training prefix."""
    rows = {row["site"]: row for row in train["rows"]}
    verify(train["group"] == "train" and train["prefix"] == 8 and len(rows) == 8, "training prefix")
    entries = [entry for entry in inventory["sites"] if entry["role"] == "train"]
    verify([entry["site"] for entry in entries] == list(rows), "exact training direction roster")
    for entry in entries:
        row = rows[entry["site"]]
        if entry["status"] != "admitted":
            verify(
                row["status"] != "admitted" and row["receipt"] == entry["upstream"]["label_receipt"], "source failure"
            )
        else:
            verify(row["status"] == "admitted", "unadmitted direction site")
    verify(sum(entry["status"] == "admitted" for entry in entries) == 7, "seven supplemented sites")
    return [(entry, rows[entry["site"]]) for entry in entries]


def verified_predictor(folder, step, train, physics, backend):
    meta = json.loads((folder / "run.json").read_bytes())
    roster = meta["roster"]
    verify(
        roster["group"] == "train" and roster["selection"] == shared.SELECTION and meta["physics"] == physics,
        "training checkpoint identity",
    )
    verify(meta["days"] == 2190 and roster["rows"][:8] == train["rows"], "six-year training prefix identity")
    ck = assess.provenance(folder, step, roster)
    required = package.SOURCES + ("compact_run", "daily_boundary", "daily_fit", "daily_reduced", "daily_canopy")
    if backend.name == "rooted":
        required += ("rooted_boundary", "rooted_model", "root_replay")
    verify(all(meta["source"].get(k) == v for k, v in scripts(required).items()), "trained predictor source")
    key = assess.fingerprint(backend.name, ck, physics, scripts(backend.sources))
    assess.guard("train", key, None)
    return (
        backend(folder, ck),
        key,
        dict(
            directory=str(folder.resolve()),
            kind=meta["kind"],
            completed=meta["completed"],
            training_arms=meta.get("arms"),
            experiment=meta.get("experiment"),
            starting=meta.get("starting"),
            roster=roster,
            training_source=meta["source"],
        ),
    )


def intervention(case, name):
    if name in fit.FIT_ARMS:
        params = np.asarray(case.params) * np.asarray(ARMS[name])
        return case, params, dict(parameters=params.tolist(), arjv=float(case.site.arjv))
    site, params, config = extra.intervene(case.site, case.params, name)
    return case._replace(site=site), params, config


def forecasts(case, predictor):
    """No reference reader is available in this function; isolate every arm."""
    from jax.experimental.checkify import JaxRuntimeError

    output, attempts, configs = {}, {}, {}
    for name in independent.ARM_NAMES:
        changed, params, config = intervention(case, name)
        configs[name] = config
        try:
            _, fields, audit = predictor(changed, params)
            obs = np.asarray(fields["obs"])
            verify(obs.shape == (2190, 6) and np.isfinite(obs).all(), "six-year forecast")
            output[name] = obs
            attempts[name] = dict(status="admitted", **audit)
        except (JaxRuntimeError, FloatingPointError, AssertionError, ValueError) as exc:
            attempts[name] = dict(status="failed", reason=f"{type(exc).__name__}: {exc}")
    return output, attempts, configs


def channel_responses(actual, forecast):
    """Six-channel central finite responses, daily-flux mean or final stock.

    The signed half-contrast before dividing by h must exceed one percent
    of the physical-base period RMS (with the spatial-score floor) to count
    as informative. Period-wise response RMSE is in physical units.
    """
    out = {}
    for window, part in independent.WINDOWS.items():
        ref = {k: scores.periods(v[part]) for k, v in actual.items()}
        pred = {k: scores.periods(v[part]) for k, v in forecast.items()}
        scale = np.maximum([scores.rms(a) for a in ref["base"]], scores.FLOOR)
        directions = {}
        for axis, (minus, plus, h) in independent.PAIRS.items():
            if not {minus, plus} <= pred.keys():
                continue
            channels = {}
            for j, channel in enumerate(OBS):
                a = (ref[plus][j] - ref[minus][j]) / (2 * h)
                b = (pred[plus][j] - pred[minus][j]) / (2 * h)
                a_daily = (actual[plus][part, j] - actual[minus][part, j]) / (2 * h)
                b_daily = (forecast[plus][part, j] - forecast[minus][part, j]) / (2 * h)
                central = float(a_daily[-1] if j in scores.STOCK else a_daily.mean())
                candidate = float(b_daily[-1] if j in scores.STOCK else b_daily.mean())
                informative = abs(central) * h >= SIGN_THRESHOLD * scale[j]
                channels[channel] = dict(
                    physical=central,
                    forecast=candidate,
                    threshold=float(SIGN_THRESHOLD * scale[j] / h),
                    informative=bool(informative),
                    same_direction=bool(np.sign(central) == np.sign(candidate)),
                    period_rmse=float(scores.rms(b - a)),
                    normalized_rmse=float(scores.rms(b - a) / scale[j]),
                    **independent.contrast(a, b),
                )
            directions[axis] = channels
        out[window] = directions
    return out


def statistic(values):
    values = [v for v in values if v is not None]
    if not values:
        return dict(n=0, mean=None, median=None, maximum=None, minimum=None)
    return dict(
        n=len(values),
        mean=float(np.mean(values)),
        median=float(np.median(values)),
        maximum=float(max(values)),
        minimum=float(min(values)),
    )


def summarize(sites):
    complete = {s: r for s, r in sites.items() if r["status"] == "admitted"}
    summary = dict(planned_sites=len(sites), complete_sites=list(complete), statuses={}, windows={})
    for record in sites.values():
        status = record["status"]
        summary["statuses"][status] = summary["statuses"].get(status, 0) + 1
    summary["attempted_arms"] = sum(len(r.get("fit_attempts", {})) for r in sites.values())
    summary["successful_arms"] = sum(
        a["status"] == "admitted" for r in sites.values() for a in r.get("fit_attempts", {}).values()
    )
    for window in independent.WINDOWS:
        # Partial success remains reported per site. These summaries are only
        # over fully matched 13-arm sites to keep comparisons interpretable.
        w = [r["windows"][window] for r in complete.values()]
        c = [r["channels"][window] for r in complete.values()]
        directions, geometry = {}, {}
        for axis in independent.PAIRS:
            sides = [r["comparison"]["directions"][axis] for r in w]
            metrics = {
                side: {k: statistic(row[side][k] for row in sides) for k in ("cosine", "norm_ratio", "relative_l2")}
                for side in ("lower", "upper", "center")
            }
            for j in OBS:
                x = [r[axis][j] for r in c]
                informed = [r for r in x if r["informative"]]
                metrics[j] = dict(
                    informative=len(informed),
                    sign_correct=sum(r["same_direction"] for r in informed),
                    physical=statistic(r["physical"] for r in x),
                    forecast=statistic(r["forecast"] for r in x),
                    normalized_rmse=statistic(r["normalized_rmse"] for r in x),
                    period_rmse=statistic(r["period_rmse"] for r in x),
                )
            directions[axis] = metrics
        for key in ("fixed", "linked", "two"):
            geometry[key] = {
                mode: {
                    "ranks": [r[mode]["geometry"][key]["rank"] for r in w],
                    "condition": statistic(r[mode]["geometry"][key]["condition"] for r in w),
                    "min_singular": statistic(r[mode]["geometry"][key]["singular"][-1] for r in w),
                    "normalized_condition": statistic(
                        r[mode]["geometry"][key]["normalized_column_condition"] for r in w
                    ),
                }
                for mode in ("physical", "forecast")
            }
            geometry[key]["weakest_abs_cosine"] = statistic(
                abs(
                    float(
                        np.dot(
                            r["physical"]["geometry"][key]["weakest_direction"],
                            r["forecast"]["geometry"][key]["weakest_direction"],
                        )
                    )
                )
                for r in w
            )
        summary["windows"][window] = dict(
            directions=directions,
            geometry=geometry,
            trajectory_rms_in_sigma=statistic(
                rms for r in w for rms in [np.mean([a["rms_in_sigma"] for a in r["comparison"]["arms"].values()])]
            ),
        )
    return summary


def compare_original(previous, site, record, arrays):
    """Compare all numeric arrays from the same original training-site report."""
    old = previous["sites"][site]
    verify(old["status"] == "admitted" and old["role"] == "train", "original training site")
    for key in ("case", "initial", "forcing", "reference", "configuration"):
        verify(old[key] == record[key], "original " + key)
    original = package.read_npz(previous["folder"] / (site + ".npz"), old["archive"])
    verify(set(arrays) == set(original), "original archive schema")
    discrepancies = {}
    for key, value in arrays.items():
        np.testing.assert_allclose(value, original[key], atol=1e-10, rtol=1e-12, err_msg=key)
        discrepancies[key] = float(np.max(np.abs(value - original[key])))
    return dict(
        arrays=len(arrays),
        exact=sum(v == 0 for v in discrepancies.values()),
        max_abs=max(discrepancies.values()),
        tolerance=dict(atol=1e-10, rtol=1e-12),
    )


def run(args, backend=assess.Daily):
    t, c = perf_counter(), process_time()
    proc, ident = runtime(args)
    verify(proc.cpu_affinity() == [args.cpu] and os.getenv("PJRT_NPROC") == "1", "single CPU")
    verify(
        all(os.getenv(k) == "1" for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")),
        "single thread",
    )
    train, inventory, inputs = independent.frozen_inputs(args.compact, args.directions)
    entries = training_entries(train, inventory)
    source = scripts(backend.sources + SOURCES)
    record = dict(
        **identity(args),
        runtime=ident,
        source=source,
        inputs=inputs,
        roster=train,
        parameters=PARAMS,
        channels=independent.CHANNELS,
        arms=list(independent.ARM_NAMES),
        sites={},
    )
    predictor, key, training = verified_predictor(args.fit, args.step, train, record["physics"], backend)
    record.update(candidate=key, fit=training, weights="original physical base sigma per three-year window")
    previous = None
    if args.reference:
        raw = (args.reference / "run.json").read_bytes()
        previous = json.loads(raw)
        verify(
            previous["fit"]["weights"] == key["fit"]["weights"] and previous["roster"] == train,
            "original joint8 checkpoint and cohort",
        )
        previous["folder"] = args.reference
        record["original"] = sha(raw)
    dest = args.output
    dest.mkdir(parents=True, exist_ok=False)
    for entry, row in entries:
        site = row["site"]
        if entry["status"] != "admitted":
            record["sites"][site] = dict(status=entry["status"], reason=entry["reason"], prior=row)
            continue
        case = independent.native_case(args.compact, ident, record["physics"], site, row)
        predicted, attempts, configs = forecasts(case, predictor)
        physical, checked, proof = independent.read_labels(args.compact, args.directions, entry, case, row)
        verify(configs == checked, "forecast and label intervention identity")
        result, arrays = independent.windows(physical, predicted)
        arrays.update({"forecast.daily." + name: v for name, v in predicted.items()})
        saved = package.save_npz(dest / (site + ".npz"), arrays)
        r = dict(
            status="admitted" if len(predicted) == len(independent.ARM_NAMES) else "model_failed",
            role=entry["role"],
            case=case.origin["case"],
            initial=case.origin["initial"],
            forcing=case.origin["forcing"],
            reference=proof,
            configuration=checked,
            windows=result,
            channels=channel_responses(physical, predicted),
            archive=saved,
            fit_attempts=attempts,
        )
        if previous is not None:
            r["original_agreement"] = compare_original(previous, site, r, arrays)
        record["sites"][site] = r
        record.update(
            peak_mib=proc.memory_info().peak_wset / 2**20, wall_s=perf_counter() - t, cpu_s=process_time() - c
        )
        verify(record["peak_mib"] < 2048, "2 GiB")
        write(dest / "run.json", record)
        print(site, r["status"], len(predicted), round(record["cpu_s"], 2), flush=True)
    verify(source == scripts(backend.sources + SOURCES) and key["protocol"] == assess.protocol(), "evaluator changed")
    record["summary"] = summarize(record["sites"])
    record.update(peak_mib=proc.memory_info().peak_wset / 2**20, wall_s=perf_counter() - t, cpu_s=process_time() - c)
    write(dest / "run.json", record)
    write(dest / "complete.json", dict(run=sha((dest / "run.json").read_bytes()), group="train"))


def options():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "compact", "directions", "fit", "output", "cache"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--step", type=int)
    parser.add_argument("--cpu", type=int, default=8)
    parser.add_argument("--backend", choices=("daily", "rooted"), default="daily")
    return parser.parse_args()


if __name__ == "__main__":
    args = options()
    if args.backend == "rooted":
        from .rooted_assess import Rooted

        run(args, Rooted)
    else:
        run(args)
