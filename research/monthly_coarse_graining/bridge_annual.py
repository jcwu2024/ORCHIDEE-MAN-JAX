"""Independent annual readback of the original eight long training stations."""

import argparse
import hashlib
import os
from pathlib import Path
from statistics import fmean
from time import perf_counter, process_time

ENV = dict(
    PJRT_NPROC="1",
    JAX_ENABLE_X64="1",
    JAX_PLATFORMS="cpu",
    OPENBLAS_NUM_THREADS="1",
    OMP_NUM_THREADS="1",
    MKL_NUM_THREADS="1",
)
GROUPS = dict(
    pair=("grouped",),
    lag=("water", "canopy"),
    direction=("rotate",),
    expand=("expand",),
    rain=("today", "weather", "living"),
)
SEEDS = (43, 71)


def options(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "cache", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--cpu", type=int, required=True)
    parser.add_argument("--group", choices=tuple(GROUPS), required=True)
    return parser.parse_args(argv)


# ruff: noqa: E402
if __name__ == "__main__":
    import psutil

    cli = options()
    os.environ.update(ENV)
    psutil.Process().cpu_affinity([cli.cpu])

import numpy as np

from . import batch_assess as batch
from . import bridge_assess as original
from . import bridge_pair_assess as pair
from . import bridge_pair_assess_summary as pair_read
from . import daily_run, seed_summary, signed_audit, weak_directions
from . import window_long as long
from .compact_audit import check_file, read_json, sha
from .confirm_inputs import worktree_identity
from .delivery_capture import verify
from .fit_horizon import write
from .fit_water import identity, scripts
from .memory_inputs import runtime
from .spatial_evidence import close

ROOT = original.ROOT
BASE = original.BRIDGE / "annual"
MAIN, BACKENDS, WINDOWS, OBS = long.MAIN, long.BACKENDS, long.WINDOWS, long.OBS
YEARS = tuple(range(1963, 2011))
CLOCKS = long.CLOCK + 48 * np.arange(1, long.DAYS + 1)
STOCK = (2, 3)
UNITS = {name: "Mg dry matter ha-1" if j in STOCK else "g C m-2 yr-1" for j, name in enumerate(OBS)}
METRICS = ("mae", "rmse", "bias", "end_error")
DAILY = ("obs", "clock", "carbon.valid")
CARBON = ("gpp", "npp", "agb", "bgb", "resp_maint", "resp_growth")


def model_grid(group):
    verify(group in GROUPS, "registered annual group")
    candidates = GROUPS[group]
    models = ("historical", "joint", *candidates)
    contrasts = tuple((m, b) for m in candidates for b in ("historical", "joint"))
    if group == "pair":
        contrasts += (("joint", "historical"),)
    return models, contrasts


def paths(root, label, seed):
    """The exact fit, long forecast and independent per-fit score receipt."""
    verify(seed in SEEDS, "registered annual seed")
    if label == "historical":
        return (
            original.historical_path(root, "fit", seed),
            original.historical_path(root, "long", seed),
            None,
            batch,
            None,
        )
    if label in ("grouped", "joint"):
        folder = root / pair.BASE / "assess" / label / str(seed)
        return root / pair.BASE / "fit" / label / str(seed), folder / "long", folder / "summary", pair, pair_read
    if label in GROUPS["lag"]:
        from . import bridge_lag_assess as assess
        from . import bridge_lag_readback as read
    elif label in GROUPS["rain"]:
        from . import bridge_rain_assess as assess
        from . import bridge_rain_readback as read
    elif label == "rotate":
        from . import bridge_direction_assess as assess
        from . import bridge_direction_readback as read

        return (
            assess.fit_path(root, seed),
            assess.forecast_path(root, seed, "long"),
            read.readback_path(root, seed),
            assess,
            read,
        )
    elif label == "expand":
        from . import bridge_expand_assess as assess
        from . import bridge_expand_readback as read

        return (
            assess.fit_path(root, seed),
            assess.forecast_path(root, "long", seed),
            read.readback_path(root, seed),
            assess,
            read,
        )
    else:
        raise ValueError("unregistered annual model")
    return (
        assess.fit_path(root, label, seed),
        assess.forecast_path(root, label, seed, "long"),
        read.readback_path(root, label, seed),
        assess,
        read,
    )


def fit_receipt(folder, ck):
    """Check the checkpoint bytes once and never restore network parameters."""
    meta = read_json(folder / "run.json", ck["report"])
    step = meta["completed"]
    weight = meta["checkpoints"][str(step)]
    filename = (folder / weight["file"]).resolve()
    verify(
        step == ck["step"]
        and weight["sha"] == ck["weights"]
        and meta["network"] == ck["network"]
        and read_json(folder / "complete.json") == dict(run=ck["report"], updates=step)
        and not (folder / "failure.json").exists()
        and filename.is_relative_to(folder.resolve()),
        "completed final annual checkpoint",
    )
    check_file(filename, ck["weights"])
    return meta


def bind_summary(folder, fit, forecast, digest, record, label, source, protocol):
    """Read only the completed reducer's metadata, not its other forecast or tables."""
    summary, proof_sha = weak_directions.complete_report(folder)
    seal = read_json(folder / "complete.json")
    proof = {Path(p).resolve(): h for p, h in summary["proof"].items()}
    verify(
        summary["objective"] == label
        and summary["seed"] == record["seed"]
        and summary["fit"] == record["fit"]
        and summary["runtime"] == record["runtime"]
        and Path(summary["fit_path"]).resolve() == fit.resolve()
        and summary["starting"] == record["starting"]
        and summary["source"] == source
        and summary["protocol"] == protocol
        and summary["scoring_protocol"] == record["protocol"]
        and tuple(summary["main"]) == MAIN
        and proof[forecast.resolve()] == digest
        and proof[fit.resolve()] == record["fit"]["report"]
        and set(seal) == {"run", *(k for k, n in summary["counts"].items() if n)}
        and all(
            summary[k] == record[k]
            for k in ("joint_fit", "historical_fit", "acceptance", "rotation", "training_windows")
            if k in summary
        ),
        "sealed independent long readback identity",
    )
    if "prediction_paths" in summary:
        verify(Path(summary["prediction_paths"]["long"]).resolve() == forecast.resolve(), "B10 long path")
    return dict(path=str(folder.resolve()), report=proof_sha, receipt=sha(folder / "complete.json"), source=source)


def load_identity(root, label, seed, ident, baseline):
    """Apply the stage's own receipt checks to sealed metadata only."""
    fit, forecast, summary_path, assess, read = paths(root, label, seed)
    record, digest = weak_directions.complete_report(forecast)
    ck = record["fit"]
    meta = fit_receipt(fit, ck)
    seal = read_json(forecast / "complete.json")
    source = assess.source_ids()
    verify(
        record["kind"] == "long"
        and record["seed"] == seed
        and record["status"] == "complete"
        and record["training_roster"] == meta["roster"]
        and record["roster"] == meta["roster"]
        and record["training_windows"] == meta["contract"]["years"]
        and meta["runtime"] == ident
        and Path(record["fit_path"]).resolve() == fit.resolve()
        and all(record["training_windows"][s] == 24 for s in MAIN)
        and tuple(record["physical"]["main"]) == MAIN
        and tuple(record["sites"]) == long.SITES
        and record["windows"] == {k: list(v) for k, v in WINDOWS.items()}
        and record["score_floor"] == list(long.shared_score.FLOOR),
        "original eight 24-year training stations and completed long archive",
    )
    if label == "historical":
        fixed = original.CONTROL[seed]
        verify(
            digest == fixed["long"] and ck["report"] == fixed["fit"] and ck["weights"] == fixed["weights"],
            "sealed historical long forecast",
        )
        batch.training_sites(meta, "long")
        batch.seed.verify_receipt(record, digest, seal, meta, ck, ident, source, batch.protocol_digest())
    elif label in ("joint", "grouped"):
        pair.training_sites(root, meta, "long", label, seed)
        verify(
            record["fit_kind"] == "pair"
            and record["objective"] == label
            and record["starting"] == meta["starting"]
            and record["training_protocol"] == pair.protocol_digest()
            and all(meta["starting"][k] == v for k, v in baseline["historical"]["ck"].items()),
            "B10 historical initialization",
        )
        pair.evaluator.verify_receipt(record, digest, seal, meta, ck, ident, source, batch.protocol_digest())
    elif label == "expand":
        old = baseline["historical"]
        admission = record["acceptance"]
        active = assess.training_sites(meta, old["meta"], "long", seed, admission)
        read.verify_receipt(record, digest, seal, (fit, meta, active, ck, old["ck"], admission), ident, source)
    else:
        joint = baseline["joint"]
        verify(meta["contract"]["joint"] == joint["ck"]["report"], "same B10 joint comparison")
        if label == "rotate":
            active = assess.training_sites(meta, joint["meta"], seed, "long")
            inputs = (fit, meta, active, ck, joint["ck"])
        else:
            active = assess.training_sites(meta, joint["meta"], label, seed, "long")
            inputs = (fit, meta, active, ck, None, None, joint["ck"])
        assess.verify_receipt(record, digest, seal, inputs, ident, source)
    summary = (
        None
        if summary_path is None
        else bind_summary(
            summary_path, fit, forecast, digest, record, label, read.source_ids(), assess.protocol_digest()
        )
    )
    return dict(
        folder=forecast,
        record=record,
        digest=digest,
        ck=ck,
        meta=meta,
        proof=dict(
            long=str(forecast.resolve()),
            report=digest,
            receipt=sha(forecast / "complete.json"),
            fit=str(fit.resolve()),
            checkpoint=ck,
            independent_summary=summary,
            training_protocol=meta["contract"]["protocol"],
            physical=record["physical"],
            source=source,
        ),
    )


def selected_npz(path, expected, keys):
    """One streamed digest and only the required numeric NPZ entries."""
    with path.open("rb") as stream:
        verify(hashlib.file_digest(stream, "sha256").hexdigest() == expected, f"archive digest: {path}")
        stream.seek(0)
        with np.load(stream, allow_pickle=False) as z:
            verify(len(z.files) == len(set(z.files)) and set(keys) <= set(z.files), "annual archive fields")
            return {k: z[k] for k in keys}


def checked_observations(fields):
    obs = fields["obs"]
    verify(
        obs.shape == (long.DAYS, len(OBS))
        and obs.dtype == np.float64
        and np.isfinite(obs).all()
        and fields["clock"].dtype.kind in "iu"
        and np.array_equal(fields["clock"], CLOCKS)
        and fields["carbon.valid"].shape == (long.DAYS,)
        and fields["carbon.valid"].dtype == np.bool_
        and fields["carbon.valid"].all(),
        "complete no-leap 48-year observation and validity clock",
    )
    return obs


def reference(folder, entry):
    fields = selected_npz(folder / "reference.npz", entry["reference"], DAILY)
    obs = checked_observations(fields)
    physical = entry["physical"]
    checks = physical["verification"]
    case = checks["initial"] if physical["study"] == "original" else checks["case"]
    control = checks["control"]
    verify(
        physical["study"] in ("original", "extension")
        and case["pass_all"]
        and control["pass_all"]
        and control["last_clock"] == long.END_CLOCK
        and np.asarray(entry["parameters"]).shape == (4,)
        and np.isfinite(entry["parameters"]).all(),
        "original-parameter physical reference",
    )
    return obs, dict(
        study=physical["study"],
        case=case["case"],
        initial=case["initial"],
        daily=control["daily"],
        parameters=entry["parameters"],
    )


def prediction(folder, entry, backend, ref):
    verify(backend in BACKENDS, "annual prediction backend")
    attempt = read_json(folder / "attempt.json", entry["attempt_receipt"])
    verify(
        close(attempt, {k: v for k, v in entry.items() if k not in ("periods", "attempt_receipt")}), "attempt receipt"
    )
    if entry["status"] != "ok":
        verify(
            entry["status"] == "failed" and entry["reason"] and not {"daily", "final", "periods"} & entry.keys(),
            "recorded forecast failure",
        )
        return None, None
    daily = selected_npz(
        folder / "base.npz", entry["daily"], (*DAILY, "carbon.live_carbon", *("carbon." + k for k in CARBON))
    )
    obs = checked_observations(daily)
    for i, name in enumerate(CARBON):
        np.testing.assert_array_equal(obs[:, i], daily["carbon." + name])
    final = selected_npz(folder / "base-end.npz", entry["final"], ("column.clock", "column.plant.carbon"))
    live, carbon = daily["carbon.live_carbon"], final["column.plant.carbon"]
    verify(
        live.shape == (long.DAYS,)
        and np.isfinite(live).all()
        and final["column.clock"].size == 1
        and int(final["column.clock"].item()) == long.END_CLOCK
        and carbon.ndim == 1
        and len(carbon) >= 12
        and np.isfinite(carbon).all()
        and entry["last_clock"] == long.END_CLOCK
        and entry["zero_days"] == int(np.sum(obs[:, 0] == 0)),
        "terminal state and forecast clock",
    )
    np.testing.assert_allclose(carbon[:12].sum(), live[-1], rtol=1e-14, atol=1e-10)
    negative = signed_audit.negative_days(obs[:, 0], CLOCKS)
    verify(
        close(negative, entry["negative"])
        and (backend == "signed" or not negative)
        and close(daily_run.summarize(obs), entry["total"]),
        "original daily carbon totals and signs",
    )
    periods = long.periods(ref, obs)
    verify(close(periods, entry["periods"]), "recomputed original T, components, annual and terminal scores")
    return obs, periods


def annual_values(obs):
    verify(obs.shape == (long.DAYS, len(OBS)) and np.isfinite(obs).all(), "full annual series")
    years = obs.reshape(len(YEARS), 365, len(OBS))
    return np.column_stack([years[:, -1, i] if i in STOCK else years[:, :, i].sum(axis=1) for i in range(len(OBS))])


def period_errors(physical, modeled, window):
    """Statistics from the annual endpoints/totals, not from the daily residuals."""
    verify(window in WINDOWS and physical.shape == (len(YEARS), len(OBS)), "annual period")
    if modeled is None:
        return {k: [None] * len(OBS) for k in METRICS}
    verify(modeled.shape == physical.shape, "annual prediction shape")
    lo, hi = WINDOWS[window]
    error = modeled[lo - YEARS[0] : hi - YEARS[0] + 1] - physical[lo - YEARS[0] : hi - YEARS[0] + 1]
    return dict(
        mae=np.abs(error).mean(axis=0),
        rmse=np.sqrt(np.mean(error**2, axis=0)),
        bias=error.mean(axis=0),
        end_error=error[-1],
    )


def collect(root, group, ident):
    models, _ = model_grid(group)
    canonical, results, proofs = {}, {}, {}
    manifests = None
    for seed in SEEDS:
        baseline = {}
        for label in models:
            item = load_identity(root, label, seed, ident, baseline)
            if label in ("historical", "joint"):
                baseline[label] = item
            record, folder = item["record"], item["folder"]
            if manifests is None:
                manifests = record["physical"]
            verify(record["physical"] == manifests, "same frozen original physical manifest")
            proofs[f"{label}/{seed}"] = item["proof"]
            for site in MAIN:
                entry = record["sites"][site]
                verify(
                    entry["role"] == "main" and entry["status"] in ("ok", "model_failed"), "sealed main station status"
                )
                ref, physical = reference(folder / site, entry)
                if site in canonical:
                    prior, origin = canonical[site]
                    verify(
                        origin == physical and np.array_equal(ref, prior),
                        "same-site physical reference or parameters changed",
                    )
                else:
                    canonical[site] = (ref, physical)
                for backend in BACKENDS:
                    attempt = entry["backends"][backend]
                    pred, original_scores = prediction(folder / site / backend, attempt, backend, ref)
                    scores = (
                        None
                        if original_scores is None
                        else {
                            w: {k: original_scores[w][k] for k in ("T", "components", "stock_end_error")}
                            for w in WINDOWS
                        }
                    )
                    results[label, seed, backend, site] = dict(
                        status=attempt["status"],
                        reason=attempt.get("reason"),
                        physical=annual_values(ref),
                        modeled=annual_values(pred) if pred is not None else None,
                        original_scores=scores,
                        reference_sha=entry["reference"],
                        daily_sha=attempt.get("daily"),
                        final_sha=attempt.get("final"),
                        attempt_sha=attempt["attempt_receipt"],
                        report=item["digest"],
                        checkpoint=item["ck"]["weights"],
                        parameters=physical["parameters"],
                        training_years=record["training_windows"][site],
                    )
            print(group, label, seed, "annual readback", flush=True)
    return results, proofs


def mean(values):
    return fmean(values) if values else None


def site_tables(results):
    """Produce a full year grid, per-station period errors and original score cross-checks."""
    annual, intervals, original_rows, attempts = [], {}, [], []
    for key, item in results.items():
        label, seed, backend, site = key
        physical, modeled = item["physical"], item["modeled"]
        okay = item["status"] == "ok"
        verify(okay == (modeled is not None) == (item["original_scores"] is not None), "annual attempt availability")
        prefix = dict(model=label, seed=seed, backend=backend, site=site, status=item["status"])
        attempts.append(
            dict(
                **prefix,
                **{
                    k: item[k]
                    for k in (
                        "reason",
                        "reference_sha",
                        "daily_sha",
                        "final_sha",
                        "attempt_sha",
                        "report",
                        "checkpoint",
                        "training_years",
                    )
                },
                **dict(
                    zip(
                        ("VCMAX25", "MAINT_RESP_SLOPE_C", "ALLOC_MIN", "RESIDENCE_TIME"),
                        item["parameters"],
                        strict=True,
                    )
                ),
            )
        )
        for i, year in enumerate(YEARS):
            values = {}
            for j, name in enumerate(OBS):
                ref = float(physical[i, j])
                pred = float(modeled[i, j]) if okay else None
                values.update(
                    {
                        f"{name}_physical": ref,
                        f"{name}_predicted": pred,
                        f"{name}_error": None if pred is None else pred - ref,
                    }
                )
            annual.append(dict(**prefix, year=year, year_end_clock=int(CLOCKS[(i + 1) * 365 - 1]), **values))
        for window, (lo, hi) in WINDOWS.items():
            metrics = period_errors(physical, modeled, window)
            for j, name in enumerate(OBS):
                values = {k: None if v[j] is None else float(v[j]) for k, v in metrics.items()}
                intervals[*key, window, name] = dict(
                    **prefix,
                    window=window,
                    first_year=lo,
                    last_year=hi,
                    years=hi - lo + 1,
                    variable=name,
                    unit=UNITS[name],
                    **values,
                    abs_bias=abs(values["bias"]) if okay else None,
                    abs_end_error=abs(values["end_error"]) if okay else None,
                )
            old = item["original_scores"][window] if okay else None
            original_rows.append(
                dict(
                    **prefix,
                    window=window,
                    T=None if old is None else old["T"],
                    **{f"component_{k}": None if old is None else old["components"][k] for k in OBS},
                    **{f"{k}_end_error": None if old is None else old["stock_end_error"][k] for k in ("AGB", "BGB")},
                )
            )
    return annual, intervals, original_rows, attempts


def station_means(intervals, models):
    rows = []
    for label in models:
        for seed in SEEDS:
            for backend in BACKENDS:
                for window in WINDOWS:
                    for name in OBS:
                        points = [intervals[label, seed, backend, site, window, name] for site in MAIN]
                        valid = [p for p in points if p["status"] == "ok"]
                        rows.append(
                            dict(
                                model=label,
                                seed=seed,
                                backend=backend,
                                window=window,
                                variable=name,
                                unit=UNITS[name],
                                expected=len(MAIN),
                                n=len(valid),
                                missing=",".join(p["site"] for p in points if p["status"] != "ok"),
                                **{
                                    metric: mean([p[metric] for p in valid])
                                    for metric in (*METRICS, "abs_bias", "abs_end_error")
                                },
                            )
                        )
    return rows


def pair_value(before, after, metric):
    """Signed bias and last-year errors remain signed; improvement uses magnitude."""
    verify(metric in METRICS, "annual paired metric")
    if before is None or after is None:
        return dict(change=None, magnitude_change=None, result=None)
    old, new = abs(before), abs(after)
    return dict(
        change=after - before,
        magnitude_change=new - old,
        result="improved" if new < old else "worse" if new > old else "tied",
    )


def paired_statistics(intervals, contrasts):
    pairs, stations = [], []
    for label, reference_name in contrasts:
        for seed in SEEDS:
            for backend in BACKENDS:
                for window in WINDOWS:
                    for variable in OBS:
                        for metric in METRICS:
                            header = dict(
                                model=label,
                                reference=reference_name,
                                seed=seed,
                                backend=backend,
                                window=window,
                                variable=variable,
                                unit=UNITS[variable],
                                metric=metric,
                            )
                            common, left, right = [], [], []
                            for site in MAIN:
                                first = intervals[reference_name, seed, backend, site, window, variable]
                                second = intervals[label, seed, backend, site, window, variable]
                                a, b = first[metric], second[metric]
                                value = pair_value(a, b, metric)
                                row = dict(
                                    **header,
                                    site=site,
                                    before_status=first["status"],
                                    after_status=second["status"],
                                    before=a,
                                    after=b,
                                    **value,
                                )
                                stations.append(row)
                                if a is not None:
                                    left.append(site)
                                if b is not None:
                                    right.append(site)
                                if a is not None and b is not None:
                                    common.append(row)
                            before = mean([r["before"] for r in common])
                            after = mean([r["after"] for r in common])
                            before_abs = mean([abs(r["before"]) for r in common])
                            after_abs = mean([abs(r["after"]) for r in common])
                            reduction = None if not before_abs else 100 * (before_abs - after_abs) / before_abs
                            pairs.append(
                                dict(
                                    **header,
                                    expected=len(MAIN),
                                    before_n=len(left),
                                    after_n=len(right),
                                    n=len(common),
                                    missing_before=",".join(s for s in MAIN if s not in left),
                                    missing_after=",".join(s for s in MAIN if s not in right),
                                    before_mean=before,
                                    after_mean=after,
                                    mean_change=mean([r["change"] for r in common]),
                                    before_magnitude=before_abs,
                                    after_magnitude=after_abs,
                                    magnitude_change=mean([r["magnitude_change"] for r in common]),
                                    reduction_pct=reduction,
                                    **{k: sum(r["result"] == k for r in common) for k in ("improved", "worse", "tied")},
                                )
                            )
    return pairs, stations


def annual_means(results, models):
    """Average each site's two completed seeds first, then those sites equally."""
    rows = []
    for label in models:
        for backend in BACKENDS:
            complete = [
                site for site in MAIN if all(results[label, s, backend, site]["modeled"] is not None for s in SEEDS)
            ]
            for i, year in enumerate(YEARS):
                quantities = {}
                for j, name in enumerate(OBS):
                    ref = mean([float(results[label, SEEDS[0], backend, s]["physical"][i, j]) for s in complete])
                    pred = mean(
                        [
                            fmean(float(results[label, seed, backend, s]["modeled"][i, j]) for seed in SEEDS)
                            for s in complete
                        ]
                    )
                    quantities.update(
                        {
                            f"{name}_physical": ref,
                            f"{name}_predicted": pred,
                            f"{name}_error": None if pred is None else pred - ref,
                        }
                    )
                rows.append(
                    dict(
                        model=label,
                        backend=backend,
                        year=year,
                        expected_sites=len(MAIN),
                        n_sites=len(complete),
                        required_seeds=len(SEEDS),
                        missing=",".join(s for s in MAIN if s not in complete),
                        **quantities,
                    )
                )
    return rows


def tables(results, group):
    models, contrasts = model_grid(group)
    verify(
        set(results) == {(m, seed, b, s) for m in models for seed in SEEDS for b in BACKENDS for s in MAIN},
        "complete planned annual slots",
    )
    annual, intervals, original_rows, attempts = site_tables(results)
    pairs, pair_sites = paired_statistics(intervals, contrasts)
    return dict(
        TRAJECTORIES=annual,
        SITE_PERIODS=list(intervals.values()),
        PERIOD_MEANS=station_means(intervals, models),
        PAIRS=pairs,
        PAIR_SITES=pair_sites,
        ANNUAL_MEANS=annual_means(results, models),
        ORIGINAL_SCORES=original_rows,
        ATTEMPTS=attempts,
        EXCLUSIONS=[
            dict(
                site=long.OLD_FAILURE,
                role="original_physical_failure",
                reason="original 48-year physical failure",
                reference="WINDOW_PROTOCOL.md / window_long.OLD_FAILURE",
            ),
            dict(
                site=long.EXTRA,
                role="additional",
                reason="additional six-year site with incomplete 24-year training arms",
                reference="WINDOW_PROTOCOL.md / window_long.EXTRA",
            ),
        ],
    )


def run(args):
    wall, cpu = perf_counter(), process_time()
    verify(args.root.resolve() == ROOT.resolve(), "fixed annual physical root")
    verify(
        args.output.resolve() == (args.root / BASE / args.group).resolve() and not args.output.exists(),
        "registered fresh annual output",
    )
    proc, ident = runtime(args)
    verify(proc.cpu_affinity() == [args.cpu] and all(os.getenv(k) == v for k, v in ENV.items()), "single CPU")
    worktree = worktree_identity()
    source_names = (
        "bridge_annual",
        "window_long",
        "long_shared",
        "shared_score",
        "daily_run",
        "signed_audit",
        "spatial_evidence",
        "bridge_assess",
        "bridge_pair_assess",
        "bridge_pair_assess_summary",
    )
    source = scripts(source_names)
    results, proofs = collect(args.root, args.group, ident)
    rows = tables(results, args.group)
    verify(source == scripts(source_names), "annual reducer source changed")
    for item in proofs.values():
        folder = Path(item["long"])
        verify(
            sha(folder / "run.json") == item["report"] and sha(folder / "complete.json") == item["receipt"],
            "long source receipt changed",
        )
        verify(sha(Path(item["fit"]) / "run.json") == item["checkpoint"]["report"], "training source receipt changed")
        if item["independent_summary"] is not None:
            summary = item["independent_summary"]
            folder = Path(summary["path"])
            verify(
                sha(folder / "run.json") == summary["report"] and sha(folder / "complete.json") == summary["receipt"],
                "independent summary receipt changed",
            )
    hashes = seed_summary.scale.export(args.output, {f"BRIDGE_ANNUAL_{name}": data for name, data in rows.items()})
    models, contrasts = model_grid(args.group)
    memory = proc.memory_info()
    record = dict(
        **identity(args),
        worktree=worktree,
        runtime=ident,
        source=source,
        group=args.group,
        models=models,
        comparisons=contrasts,
        original_eight=list(MAIN),
        seeds=SEEDS,
        backends=BACKENDS,
        years=YEARS,
        windows=WINDOWS,
        main_window="future24",
        units=UNITS,
        inputs=proofs,
        counts={k: len(v) for k, v in rows.items()},
        cpu_s=process_time() - cpu,
        wall_s=perf_counter() - wall,
        peak_mib=memory.peak_wset / 2**20,
        peak_private_mib=memory.peak_pagefile / 2**20,
    )
    write(args.output / "run.json", record)
    write(args.output / "complete.json", dict(run=sha(args.output / "run.json"), **hashes))
    print(args.group, record["counts"], record["cpu_s"], flush=True)
    return record


if __name__ == "__main__":
    run(cli)
