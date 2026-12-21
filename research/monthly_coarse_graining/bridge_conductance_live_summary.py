"""Independently read the B11d signed archives against each seed's original B3 trajectory."""

import argparse
import os
from itertools import product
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


def options(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "output", "cache"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--gate-sha", required=True)
    parser.add_argument("--cpu", type=int, required=True)
    return parser.parse_args(argv)


if __name__ == "__main__":
    import psutil

    cli = options()
    os.environ.update(ENV)
    psutil.Process().cpu_affinity([cli.cpu])

# ruff: noqa: E402
import numpy as np

from . import bridge_conductance_live as live
from . import bridge_excess_live_summary as previous
from . import bridge_metrics as metrics
from . import bridge_report as audit
from .compact_audit import read_json, sha
from .delivery_capture import verify
from .fit_horizon import write
from .fit_water import identity, scripts
from .memory_inputs import runtime

MODES = ("old", live.MODE)
SOURCES = tuple(
    dict.fromkeys(
        (
            *live.SOURCES,
            "bridge_metrics",
            "bridge_report",
            "bridge_excess_live_summary",
            "bridge_swap",
            "bridge_conductance_live_summary",
        )
    )
)
TABLES = (
    "ATTEMPTS",
    "SITES",
    "CONDUCTANCE",
    "TARGET_ENTRIES",
    "LAYER_ENTRIES",
    "SUPPLY_ENTRIES",
    "PERIOD_ENTRIES",
    "RESPONSE_ENTRIES",
)


def terminal_schema(old, current):
    """The extra recurrent memory is the only change in terminal array schema."""
    keys = {k for k in old if k.startswith("column.")}
    verify(keys == {k for k in current if k.startswith("column.")}, "B11 terminal field set")
    for k in keys:
        a, b = old[k], current[k]
        verify(
            a.dtype == b.dtype
            and ((a.shape == (48,) and b.shape == (live.MEMORY,)) if k == "column.memory" else a.shape == b.shape),
            (k, "B11 terminal shape"),
        )


def process_entries(key, z, pred, sw, base, rows):
    """Use the same B3 layer, supply, time partition and perturbation measures."""
    err = metrics.error_fields(z, pred)
    row, layers = metrics.shape_metrics(key, pred, err, delta=False)
    rows["TARGET_ENTRIES"].append(row)
    rows["LAYER_ENTRIES"].extend(layers)
    rows["SUPPLY_ENTRIES"].append(dict(**key, **metrics.path_metrics(z, pred, sw, err)))
    rows["PERIOD_ENTRIES"].extend(metrics.by_period(key, z, pred, sw, err))
    if key["arm"] == "base":
        return z, pred, err
    if base is not None:
        ref, forecast, err0 = base
        changes = {k: x - err0[k] for k, x in err.items()}
        delta, layers = metrics.shape_metrics(key, pred, changes, delta=True)
        rows["TARGET_ENTRIES"].append(delta)
        rows["LAYER_ENTRIES"].extend(layers)
        rows["RESPONSE_ENTRIES"].append(metrics.response(key, z, pred, sw, (ref, forecast)))
    return base


def site_scores(key, truth, obs, moments, saved, rows):
    eligible = {mode for mode, arms in obs.items() if tuple(arms) == live.ARMS}
    verify(set(saved) == eligible, "complete score denominator")
    for mode in MODES:
        if mode not in eligible:
            continue
        score = live.floor.b.error_channels(truth, obs[mode])["metrics"]
        verify(score == saved[mode], "independent carbon score")
        for field, value in zip(("A", "D"), audit.raw_score(truth, obs[mode]), strict=True):
            audit.close(score[field], value, (mode, field, "calendar reduction"))
        rows["SITES"].append(dict(**key, mode=mode, **score, **previous.average_arms(moments[mode])))


def rebuild_site(seed, site, data, origin, history, output, current, rows):
    case, folder, row, ticket = live.floor.b3_site(data, site, origin, history)
    new = read_json(output / site / "site.json", current["receipts"][site])
    verify(
        new["site"] == site
        and new["case"] == row["case"]
        and new["report"] == row["report"]
        and new["reference"] == row["arms"]
        and tuple(new["arms"]) == live.ARMS,
        "B11d site identity",
    )
    supply, humidity = live.selection(current["binding"])
    sw = np.asarray(case.days.air.swdown)
    # B3 uses the light mask of the C3 inlet itself, on the original clock.
    lit = sw > metrics.GATE
    key = dict(seed=seed, site=site, cohort=audit.cohort(site))
    carbon, obs, levels, process_base, level_base = {}, {m: {} for m in MODES}, {m: [] for m in MODES}, {}, {}
    for arm in live.ARMS:
        actual, z = live.trace.shared_data.reference(folder, row, case, arm)
        np.testing.assert_array_equal(z["clock"], case.days.end_clock)
        verify(z["carbon.valid"].all() and np.abs(z["carbon.balance"]).max() < live.ATOL, "teacher carbon")
        carbon[arm] = z["obs"]
        old, candidate = ticket["arms"][arm], new["arms"][arm]
        np.testing.assert_array_equal(candidate["params"], actual)
        verify(candidate["parent_status"] == old["status"], "original status receipt")
        ref, pred = None, None
        if old["status"] == "ok":
            np.testing.assert_array_equal(old["params"], actual)
            verify(candidate["parent"] == old["sha"], "original trace digest")
            ref = live.read.load_forecast(origin / site / f"{arm}.npz", old, case)
        else:
            verify(old["status"] == "failed" and old["reason"] == candidate["parent_reason"], "original failure")
        attempt = dict(
            **key,
            arm=arm,
            status=candidate["status"],
            reason=candidate.get("reason", ""),
            old_status=old["status"],
            old_reason=old.get("reason", ""),
            cpu_s=candidate["cpu_s"],
            wall_s=candidate["wall_s"],
            light_steps=int(lit.sum()),
        )
        if candidate["status"] == "ok":
            pred = live.raw_prediction(output / site / f"{arm}.npz", candidate, case, supply, humidity)
            if ref is not None:
                terminal_schema(ref, pred)
            attempt.update(
                sha=candidate["sha"],
                max_carbon_residual=max(candidate["closure"].values()),
                negative_days=candidate["negative_days"],
                below=candidate["lower"]["negative"],
                lower_enforced=humidity,
                prediction_cpu_s=candidate["timing"]["cpu_s"],
            )
            gs = candidate["conductance"]
            rows["CONDUCTANCE"].append(
                dict(**key, arm=arm, **{f"{name}_{k}": v for name, record in gs.items() for k, v in record.items()})
            )
        else:
            verify(candidate["status"] == "failed" and candidate["reason"], "unreported B11 forecast failure")
        rows["ATTEMPTS"].append(attempt)
        truth = previous.values(z, lit)
        for mode, packet in zip(MODES, (ref, pred), strict=True):
            if packet is None:
                continue
            obs[mode][arm] = packet["obs"]
            process_base[mode] = process_entries(
                dict(**key, mode=mode, arm=arm), z, packet, sw, process_base.get(mode), rows
            )
            values = previous.values(packet, lit)
            levels[mode].append(previous.moments(truth, values, level_base.get(mode)))
            if arm == "base":
                level_base[mode] = truth, values
    site_scores(key, carbon, obs, levels, new["scores"], rows)


def compare_sites(rows, sites):
    """B7-style common complete stations, each arm already equally weighted."""
    selected = {(r["seed"], r["site"], r["mode"]): r for r in rows}
    verify(len(selected) == len(rows), "duplicate station score")
    fields = dict.fromkeys(["A", "D"] + [k for row in rows for k in row if k not in ("seed", "site", "cohort", "mode")])
    result = []
    for cohort in ("all58", "long8", "other50"):
        group = [s for s in sites if cohort == "all58" or audit.cohort(s) == cohort]
        for seeds in ((43,), (71,), live.SEEDS):
            eligible = {m: [s for s in group if all((i, s, m) in selected for i in seeds)] for m in MODES}
            common = [s for s in group if all(s in eligible[m] for m in MODES)]
            label = str(seeds[0]) if len(seeds) == 1 else "both"
            for field in fields:
                record = dict(
                    cohort=cohort,
                    seed=label,
                    metric=field,
                    n=len(common),
                    expected=len(group),
                    old_available=len(eligible["old"]),
                    joint_available=len(eligible[live.MODE]),
                    missing=",".join(s for s in group if s not in common),
                )
                if common:
                    values = {
                        m: np.asarray([fmean(selected[i, s, m][field] for i in seeds) for s in common]) for m in MODES
                    }
                    delta = values[live.MODE] - values["old"]
                    record.update(
                        old=float(values["old"].mean()),
                        joint=float(values[live.MODE].mean()),
                        old_change=float(delta.mean()),
                        old_lower=int((delta < 0).sum()),
                        old_higher=int((delta > 0).sum()),
                        old_equal=int((delta == 0).sum()),
                    )
                result.append(record)
    return result


def decision(pairs):
    chosen = [r for r in pairs if r["cohort"] == "all58" and r["seed"] != "both" and r["metric"] in ("A", "D")]
    verify(
        len(chosen) == 4 and {(r["seed"], r["metric"]) for r in chosen} == set(product(("43", "71"), ("A", "D"))),
        "registered B11d primary comparisons",
    )
    return all(r["n"] == r["expected"] == live.N_SITES and r["old_change"] < 0 and r["old_lower"] >= 30 for r in chosen)


def conductance_totals(rows):
    """Extrema and pooled step counts, with failures in the trajectory denominator."""
    result = []
    for seeds in ((43,), (71,), live.SEEDS):
        part = [r for r in rows if r["seed"] in seeds]
        label = str(seeds[0]) if len(seeds) == 1 else "both"
        record = dict(seed=label, planned=live.N_SITES * len(live.ARMS) * len(seeds), completed=len(part))
        if part:
            for name in ("first", "actual"):
                for field in ("steps", "abs_gt_1", "abs_gt_1e6"):
                    record[f"{name}_{field}"] = sum(r[f"{name}_{field}"] for r in part)
                record[f"{name}_minimum"] = min(r[f"{name}_minimum"] for r in part)
                record[f"{name}_maximum"] = max(r[f"{name}_maximum"] for r in part)
            record.update(
                daily_sum_days=sum(r["daily_sum_days"] for r in part),
                daily_sum_max_abs=max(r["daily_sum_max_abs"] for r in part),
                daily_sum_over_atol=sum(r["daily_sum_over_atol"] for r in part),
            )
        result.append(record)
    return result


def process_pairs(rows):
    """Reuse the B3 paired-arm/station calculation with the two current mode labels."""
    groups = (
        (
            "TARGET_ENTRIES",
            "targets",
            (
                "shumdiag_mae",
                "stempdiag_mae",
                "qsurf_mae",
                "humrel_mae",
                "growth_mae",
                "roots_mae",
                "GPP_mae",
                "Ra_mae",
                "AGB_mae",
                "BGB_mae",
            ),
        ),
        (
            "SUPPLY_ENTRIES",
            "supply",
            ("light_switch_rate", "active_error_rate", "both_wet_h_mae", "root_support_miss", "root_tv"),
        ),
        ("RESPONSE_ENTRIES", "response", tuple(k + "_error_abs" for k in audit.RESPONSE_VARS)),
    )
    result = []
    for table, name, fields in groups:
        if not rows[table]:
            continue
        inputs = [dict(r, mode="short" if r["mode"] == "old" else "extended") for r in rows[table]]
        for item in audit.paired(inputs, name, fields):
            item["old"], item["joint"] = item.pop("short"), item.pop("extended")
            result.append(item)
    return result


def aggregates(rows):
    result = {}
    for name, table, dimensions, counts in (
        ("TARGETS", "TARGET_ENTRIES", ("kind",), ()),
        ("LAYERS", "LAYER_ENTRIES", ("kind", "layer"), ()),
        (
            "SUPPLY",
            "SUPPLY_ENTRIES",
            (),
            ("day_count", "light_steps", "both_wet_steps", "light_switch_count", "both_photo_steps", "both_photo_days"),
        ),
        ("PERIODS", "PERIOD_ENTRIES", ("kind", "group"), ("steps",)),
        ("SCORES", "SITES", (), ()),
    ):
        if rows[table]:
            result[name] = audit.aggregate(
                rows[table], dimensions, counts=counts, fields=("A", "D") if table == "SITES" else None
            )
    if rows["RESPONSE_ENTRIES"]:
        result["RESPONSE"] = audit.response_summary(rows["RESPONSE_ENTRIES"])
    result["PROCESS_PAIRS"] = process_pairs(rows)
    return result


def run(args):
    start, wall = process_time(), perf_counter()
    proc, ident = runtime(args)
    ids = identity(args)
    live.trace.batch_parents.check_runtime(args, ids)
    verify(
        live.digest_valid(args.gate_sha)
        and args.output.resolve() == (args.root / live.BASE / "live_summary").resolve()
        and all(os.getenv(k) == v for k, v in ENV.items())
        and sha(live.PLAN) == live.PROTOCOL,
        "B11d summary scope",
    )
    # The delayed summary is also bound to the actual qualifying candidate
    # and both prerequisite controls. No gate is inferred from predictions.
    bound = {}
    for seed in live.SEEDS:
        _, _, head, info = live.guard.ready(args.root, seed, ident, args.gate_sha)
        live.selection(info, head)
        bound[seed] = info
    verify(bound[43]["gate"] == bound[71]["gate"] and bound[43]["control"] == bound[71]["control"], "paired gate")
    code = scripts(SOURCES)
    data = live.trace.inputs(args.root, ident)
    rows = {k: [] for k in TABLES}
    inputs, jobs = {}, {}
    for seed in live.SEEDS:
        origin = args.root / live.BASE.parent / "trace/extended" / str(seed)
        history, old_sha = live.read.trace_receipt(origin, ident, data, "extended", seed, False)
        path = args.root / live.BASE / "live" / str(seed)
        current, new_sha = live.sealed(path, seed, args.gate_sha)
        verify(
            current["trace"] == old_sha
            and current["runtime"] == ident
            and current["binding"] == bound[seed]
            and current["checkpoint"] == history["checkpoint"]
            and current["selection"] == data.evidence
            and current["sites"] == history["sites"]
            and set(current["sites"]) == set(data.rows),
            "B11d independent readback binding",
        )
        inputs[str(seed)] = dict(old=old_sha, joint=new_sha, binding=bound[seed])
        jobs[seed] = origin, history, path, current
    for seed, (origin, history, path, current) in jobs.items():
        first = len(rows["ATTEMPTS"])
        for index, site in enumerate(current["sites"]):
            rebuild_site(seed, site, data, origin, history, path, current, rows)
            if (index + 1) % 10 == 0 or index + 1 == live.N_SITES:
                print(seed, index + 1, round(process_time() - start, 2), flush=True)
        attempts = rows["ATTEMPTS"][first:]
        verify(
            len(attempts) == live.N_SITES * len(live.ARMS)
            and sum(a["status"] == "ok" for a in attempts) == current["successes"]
            and sum(a["status"] == "failed" for a in attempts) == current["failures"],
            "complete B11 attempts",
        )
    verify(
        len(rows["ATTEMPTS"]) == live.N_SITES * len(live.ARMS) * len(live.SEEDS)
        and len({(r["seed"], r["site"], r["arm"]) for r in rows["ATTEMPTS"]}) == len(rows["ATTEMPTS"]),
        "full two-seed denominator",
    )
    rows["PAIRS"] = compare_sites(rows["SITES"], sorted(data.rows))
    passed = decision(rows["PAIRS"])
    rows["CONDUCTANCE_TOTALS"] = conductance_totals(rows["CONDUCTANCE"])
    rows.update(aggregates(rows))
    verify(
        code == scripts(SOURCES)
        and sha(args.root / live.BASE / "report/run.json") == args.gate_sha
        and all(
            sha(path / "run.json") == inputs[str(seed)]["joint"]
            and sha(origin / "run.json") == inputs[str(seed)]["old"]
            for seed, (origin, _, path, _) in jobs.items()
        )
        and proc.cpu_affinity() == [args.cpu],
        "changed source or input while reading B11d",
    )
    args.output.mkdir(parents=True, exist_ok=False)
    files = {k: audit.save(args.output / f"BRIDGE_CONDUCTANCE_LIVE_{k}.tsv", v) for k, v in rows.items() if v}
    r = dict(
        **ids,
        runtime=ident,
        source=code,
        protocol=live.PROTOCOL,
        gate_sha=args.gate_sha,
        inputs=inputs,
        files=files,
        passed=passed,
        attempts=len(rows["ATTEMPTS"]),
        cpu_s=process_time() - start,
        wall_s=perf_counter() - wall,
        peak_mib=proc.memory_info().peak_wset / 2**20,
    )
    write(args.output / "run.json", r)
    write(args.output / "complete.json", dict(run=sha(args.output / "run.json")))
    print(passed, r["cpu_s"], r["peak_mib"], flush=True)


if __name__ == "__main__":
    run(cli)
