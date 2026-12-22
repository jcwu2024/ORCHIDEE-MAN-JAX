"""Read-only B23b, B24b and B25 training and shared-control cost summaries."""

import argparse
import os
from collections import Counter
from math import fsum, isfinite
from pathlib import Path
from statistics import fmean, median
from time import perf_counter, process_time

ENV = dict(
    PJRT_NPROC="1",
    JAX_ENABLE_X64="1",
    JAX_PLATFORMS="cpu",
    OPENBLAS_NUM_THREADS="1",
    OMP_NUM_THREADS="1",
    MKL_NUM_THREADS="1",
)
ROOT = Path("E:/ORCHIDEE-MAN-JAX")
BASE = Path("outputs/research/monthly_coarse_graining/bridge_644ca7bf")
GROUPS = {"enrich": ("enrich",), "leaf": ("leaf", "leaf_pair"), "combined": ("joint20", "grouped20")}
SEEDS = (43, 71)
ARMS = ("base", "vc90", "vc110", "slow_minus", "slow_plus")
LEAF_WEIGHTS = {"leaf": (1, 0), "leaf_pair": (1, 1)}
EPOCHS, STATIONS = 4, 58


def options(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "cache", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--group", choices=tuple(GROUPS), required=True)
    parser.add_argument("--cpu", type=int, required=True)
    return parser.parse_args(argv)


# ruff: noqa: E402
if __name__ == "__main__":
    import psutil

    cli = options()
    os.environ.update(ENV)
    psutil.Process().cpu_affinity([cli.cpu])

from . import bridge_direction_cost as direction
from . import bridge_report
from . import bridge_stage_cost as stage
from .bridge_lag_cost import build_cost, window_builds
from .compact_audit import read_json, sha
from .confirm_inputs import worktree_identity
from .delivery_capture import verify
from .fit_horizon import write
from .fit_water import identity, scripts
from .memory_inputs import runtime


def module_for(group):
    if group == "enrich":
        from . import bridge_enrich_fit as fit
    elif group == "leaf":
        from . import bridge_leaf_fit as fit
    elif group == "combined":
        from . import bridge_combined_fit as fit
    else:
        raise ValueError("unregistered trial budget")
    verify(fit.BASE == BASE / group and tuple(fit.SEEDS) == SEEDS, "trial training directory")
    return fit


def protocol(group, fit):
    owner = fit.leaf if group == "leaf" else fit
    verify(sha(owner.PLAN) == owner.PLAN_SHA, "frozen training protocol")
    return owner.PLAN_SHA


def source_ids(fit):
    return tuple(
        dict.fromkeys(
            (
                *fit.SOURCES,
                "bridge_trial_cost",
                "bridge_direction_cost",
                "bridge_stage_cost",
                "bridge_lag_cost",
                "bridge_report",
            )
        )
    )


def output_path(root, group):
    verify(group in GROUPS, "registered trial budget")
    return Path(root) / BASE / group / "budget/fit"


def fit_path(root, group, fit, mode, seed):
    return fit.location(root, "fit" if group == "enrich" else mode, seed)


def expected_years(group):
    nlong = 20 if group == "combined" else 8
    return nlong, 5 * (24 * nlong + 6 * (STATIONS - nlong))


def long_epoch(rows, epoch, mode, seed, expected):
    """B10's equal-station reduction, with the B25 20-long-site year denominator."""
    years = sum(v["years"] for r in rows for v in r["examples"])
    verify(years == expected, "B25 complete epoch arm-years")
    return dict(
        mode=mode,
        seed=seed,
        epoch=epoch,
        steps=len(rows),
        days=365 * years,
        **{k: fmean(r[k] for r in rows) for k in ("loss", "original", "smooth_B", "smooth_D", "A", "B", "D", "update")},
        grad_median=median(r["norm"] for r in rows),
        max_gradient=max(r["norm"] for r in rows),
        clipped=sum(r["norm"] > 1 for r in rows),
        max_repeat=max(r["base_repeat"] for r in rows),
        max_balance=max(v["stats"][7] for r in rows for v in r["examples"]),
        reference_norm=fmean(r["cotangent_norm"] for r in rows),
        cpu_s=fsum(r["cpu_s"] for r in rows),
        wall_s=fsum(r["wall_s"] for r in rows),
        extra_forward_cpu_s=fsum(r["extra_forward"]["cpu_s"] for r in rows),
    )


def exposure(rows, years):
    """Authenticate one complete five-arm update for every station in the epoch."""
    stations = set()
    arms = Counter()
    arm_years = Counter()
    for r in rows:
        entries = r["examples"]
        verify(len(entries) == len(ARMS), "one five-arm update")
        site = entries[0]["key"][0]
        verify(
            site in years
            and site not in stations
            and [tuple(e["key"]) for e in entries] == [(site, arm) for arm in ARMS]
            and all(e["years"] == years[site] for e in entries),
            "matched epoch station, arms and duration",
        )
        stations.add(site)
        arms.update(e["key"][1] for e in entries)
        for e in entries:
            arm_years[e["key"][1]] += e["years"]
    verify(stations == set(years) and len(rows) == STATIONS, "complete station epoch")
    return dict(
        examples=sum(arms.values()),
        years=sum(arm_years.values()),
        short_stations=sum(years[s] == 6 for s in stations),
        long_stations=sum(years[s] == 24 for s in stations),
        short_arm_years=5 * 6 * sum(years[s] == 6 for s in stations),
        long_arm_years=5 * 24 * sum(years[s] == 24 for s in stations),
        **{f"{arm}_examples": arms[arm] for arm in ARMS},
        **{f"{arm}_years": arm_years[arm] for arm in ARMS},
    )


def enrich_epoch(rows, years, seen):
    counts, arm_years = Counter(), Counter()
    concentrations = {1.0: [], 1.2: []}
    for r in rows:
        site = r["examples"][0]["key"][0]
        factor = r["factor"]
        verify(factor in concentrations and (factor == 1.0 or years[site] == 6), "registered B23 CO2 exposure")
        seen.setdefault(site, []).append(factor)
        counts[factor] += 1
        arm_years[factor] += len(ARMS) * years[site]
        actual = r["co2"]["actual"]
        verify(len(actual) == years[site] and all(isfinite(x) and x > 0 for x in actual), "B23 exposure concentration")
        concentrations[factor].extend(actual)
    result = {}
    for label, factor in (("ordinary", 1.0), ("enriched", 1.2)):
        data = concentrations[factor]
        result.update(
            {
                label + "_stations": counts[factor],
                label + "_examples": len(ARMS) * counts[factor],
                label + "_arm_years": arm_years[factor],
                label + "_co2_min": min(data) if data else None,
                label + "_co2_max": max(data) if data else None,
            }
        )
    return result


def leaf_epoch(rows, mode):
    terms, level, response, wrong, base_wrong, lai, base_lai, denominators = [], [], [], [], [], [], [], []
    weights = LEAF_WEIGHTS[mode]
    for r in rows:
        item = r["leaf"]
        n = r["examples"][0]["years"] * 365
        for key in ("level", "response", "wrong_days", "lai_mae"):
            verify(
                len(item[key]) == len(ARMS) and all(isfinite(v) and v >= 0 for v in item[key]),
                "B24b five-arm LAI statistics",
            )
        verify(
            item["mode"] == mode
            and all(v == int(v) and v <= n for v in item["wrong_days"])
            and abs(item["added"] - weights[0] * fmean(item["level"]) - weights[1] * fmean(item["response"][1:]))
            <= 1e-8
            and abs(item["objective_value"] - r["loss"] - item["added"]) <= 1e-8,
            "B24b original and new objective identity",
        )
        terms.append(item)
        level.append(fmean(item["level"]))
        response.append(fmean(item["response"][1:]))
        wrong.append(sum(item["wrong_days"]))
        base_wrong.append(item["wrong_days"][0] / n)
        lai.append(fmean(item["lai_mae"]))
        base_lai.append(item["lai_mae"][0])
        denominators.append(n * len(ARMS))
    return dict(
        leaf_level=fmean(level),
        leaf_response=fmean(response),
        leaf_added=fmean(t["added"] for t in terms),
        total_objective=fmean(t["objective_value"] for t in terms),
        wrong_layer_rate=fmean(a / b for a, b in zip(wrong, denominators, strict=True)),
        wrong_layer_arm_days=sum(wrong),
        wrong_layer_rate_arm_day_weighted=sum(wrong) / sum(denominators),
        base_wrong_layer_rate=fmean(base_wrong),
        lai_mae=fmean(lai),
        base_lai_mae=fmean(base_lai),
        leaf_adjoint_norm=fmean(t["adjoint_norm"] for t in terms),
        leaf_adjoint_max=max(t["adjoint_norm"] for t in terms),
        **{
            "max_leaf_check_" + k: max(t["checks"][k] for t in terms)
            for k in ("level", "response", "adjoint", "objective", "dawn")
        },
    )


def epochs(record, group, mode, seed):
    history, contract = record["history"], record["contract"]
    years = contract["years"]
    nlong, expected = expected_years(group)
    verify(
        len(years) == STATIONS
        and set(years.values()) == {6, 24}
        and sum(v == 24 for v in years.values()) == nlong
        and len(history) == record["completed"] == EPOCHS * STATIONS
        and [r["step"] for r in history] == list(range(1, EPOCHS * STATIONS + 1))
        and contract["total_years"] == EPOCHS * expected
        and contract["seed"] == seed,
        "registered complete training exposure",
    )
    entries, seen = [], {}
    for epoch in range(1, EPOCHS + 1):
        rows = [r for r in history if r["epoch"] == epoch]
        counts = exposure(rows, years)
        verify(counts["years"] == expected, "one full trial epoch arm-years")
        base = (
            long_epoch(rows, epoch, mode, seed, expected)
            if group == "combined"
            else stage.pair_epoch(history, epoch, mode, seed)
        )
        parts = [e["parts"] for r in rows for e in r["examples"]]
        verify(all(len(p) == 15 for p in parts), "five carbon and ten water/heat losses")
        carbon = fmean(fmean(p[:5]) for p in parts)
        boundary = fmean(fmean(p[5:]) for p in parts)
        verify(abs(carbon + boundary - base["original"]) <= 1e-8, "native objective component identity")
        base.update(
            **counts,
            b10_objective=base["loss"],
            total_objective=base["loss"],
            native_carbon_loss=carbon,
            native_boundary_loss=boundary,
            extra_forward_wall_s=fsum(r["extra_forward"]["wall_s"] for r in rows),
            grad_mean=fmean(r["norm"] for r in rows),
            max_update=max(r["update"] for r in rows),
        )
        if group == "enrich":
            base.update(enrich_epoch(rows, years, seen))
        elif group == "leaf":
            verify(tuple(contract["leaf_weights"]) == LEAF_WEIGHTS[mode], "B24b registered LAI weights")
            base.update(leaf_epoch(rows, mode))
        entries.append(base)
    if group == "enrich":
        rotated = set(contract["rotated_sites"])
        verify(
            set(seen) == set(years)
            and len(rotated) == len(contract["rotated_sites"])
            and rotated <= set(years)
            and all(
                len(v) == 4 and (v in ([1.0, 1.2, 1.0, 1.2], [1.2, 1.0, 1.2, 1.0]) if s in rotated else v == [1.0] * 4)
                for s, v in seen.items()
            ),
            "B23 alternating two enriched epochs only at admitted short sites",
        )
    verify(sum(r["years"] for r in entries) == contract["total_years"], "complete trial arm-year accounting")
    return entries


def control_rows(group, record, seed):
    if group == "enrich":
        rows = direction.control_rows(record, seed)
        for row in rows:
            check = record["checks"][row["comparison"]]
            row.update(
                mode="enrich",
                factor=check["factor"],
                step=check["step"],
                history_max_abs=check["history_max_abs"],
                co2_min=min(check["co2"]["actual"]),
                co2_max=max(check["co2"]["actual"]),
                chargeable=False,
            )
        return rows
    if group == "leaf":
        rows = []
        for name, check in record["checks"].items():
            for mode, detail in check["experiments"].items():
                leaf = detail["leaf"]
                row = dict(
                    seed=seed,
                    comparison=name,
                    mode=mode,
                    site=check["site"],
                    years=check["years"],
                    chargeable=False,
                    total_objective=leaf["objective_value"],
                    leaf_added=leaf["added"],
                    leaf_level=fmean(leaf["level"]),
                    leaf_response=fmean(leaf["response"][1:]),
                    wrong_layer_rate=sum(leaf["wrong_days"]) / (365 * check["years"] * len(ARMS)),
                    lai_mae=fmean(leaf["lai_mae"]),
                    leaf_adjoint_norm=leaf["adjoint_norm"],
                    execution_cpu_s=detail["elapsed"]["cpu_s"],
                    execution_wall_s=detail["elapsed"]["wall_s"],
                    **{"leaf_check_" + k: v for k, v in leaf["checks"].items()},
                )
                if mode == "control":
                    paired = check["comparison"]
                    row.update(
                        reference_cpu_s=check["old"]["cpu_s"],
                        reference_wall_s=check["old"]["wall_s"],
                        **{
                            k: paired[k]
                            for k in ("max_abs", "discrete_equal", "norm", "update", "base_repeat", "cotangent_norm")
                        },
                        **{"error_" + k: v for k, v in paired["errors"].items()},
                    )
                else:
                    row.update(
                        **{k: detail[k] for k in ("gradient_change", "norm", "update")},
                        **{"error_" + k: v for k, v in detail["errors"].items()},
                    )
                rows.append(row)
        return rows
    return [
        dict(
            seed=seed,
            comparison=name,
            mode="shared",
            site=r["site"],
            years=r["years"],
            chargeable=False,
            grouped_cpu_s=r["grouped"]["cpu_s"],
            grouped_wall_s=r["grouped"]["wall_s"],
            joint_cpu_s=r["joint"]["cpu_s"],
            joint_wall_s=r["joint"]["wall_s"],
            serial_arms_cpu_s=fsum(a["cpu_s"] for a in r["arms"]),
            **{k: r[k] for k in ("gradient", "adam", "original_norm", "joint_norm", "cotangent_norm", "base_repeat")},
            **{"max_" + k: max(a[k] for a in r["arms"]) for k in ("daily", "loss", "parts", "stats", "gradient")},
            **{"delta_" + k: value for k, value in r["paired_errors"].items()},
            **build_cost([r["build"]]),
        )
        for name, r in record["checks"].items()
    ]


def control_identity(control, model, group, protocol_sha, ident):
    contract = model["contract"]
    expected = dict(contract, control=True, control_report=None)
    if group == "leaf":
        expected.update(leaf_mode="control", leaf_weights=[0, 0])
    elif group == "combined":
        expected.update(phase="control", objective="joint", coefficients=[1, 1])
    verify(
        control["contract"] == expected
        and control["control"] is True
        and model["control"] is False
        and control["runtime"] == model["runtime"] == ident
        and control["source"] == model["source"]
        and control["physics"] == model["physics"]
        and control["network"] == model["network"]
        and control["starting"] == model["starting"]
        and control["initial"] == model["initial"]
        and control["contract"]["protocol"] == contract["protocol"] == protocol_sha,
        "same-seed shared real control receipt",
    )
    if group == "combined":
        verify(
            control["sources_checked"] == model["sources_checked"] and not control.get("checkpoints"),
            "B25 three-sample control without training checkpoints",
        )
    else:
        verify(
            set(control["checkpoints"]) == {"0"}
            and all(control["checkpoints"]["0"][k] == v for k, v in model["initial"].items()),
            "shared control initial weights and Adam",
        )


def check_models(models, group):
    first = models[0]
    for other in models[1:]:
        verify(
            all(
                first[k] == other[k]
                for k in (
                    "runtime",
                    "physics",
                    "source",
                    "initial",
                    "starting",
                    "network",
                    "roster",
                    "arms",
                    "rate",
                    "batch",
                    "epochs",
                )
            )
            and all(
                first["contract"][k] == other["contract"][k]
                for k in ("years", "inputs", "schedule", "protocol", "control_report", "total_years", "updates")
            ),
            "matched same-seed treatments and single shared control",
        )
        if group == "leaf":
            verify(
                first["contract"]["joint"] == other["contract"]["joint"]
                and first["contract"]["coefficients"] == other["contract"]["coefficients"],
                "same B24b original B/D",
            )
        elif group == "combined":
            verify(first["sources_checked"] == other["sources_checked"], "same B25 parent and reference releases")


def process_costs(folder, record, stamp, group, phase, proof):
    """Reuse the B18 resume ledger, adding actual private memory and extra control builds."""
    segments = direction.processes(folder, record, stamp, proof)
    for i, segment in enumerate(segments, 1):
        meta = (
            record if segment["report"] == stamp else read_json(Path(segment["folder"]) / "run.json", segment["report"])
        )
        private = meta.get("peak_private_mib", meta.get("private_mib"))
        verify(private is None or isfinite(private) and private >= 0, "private memory receipt")
        extra = []
        if phase == "control" and group == "leaf":
            extra = window_builds(meta["original_builds"])
        elif phase == "control" and group == "combined":
            extra = [r["build"] for r in meta["checks"].values()]
        extra_cost = build_cost(extra)
        segment.update(
            process=i,
            peak_private_mib=private,
            main_build_cpu_s=segment["build_cpu_s"],
            main_build_wall_s=segment["build_wall_s"],
            reference_build_cpu_s=extra_cost["build_cpu_s"],
            reference_build_wall_s=extra_cost["build_wall_s"],
            build_cpu_s=segment["build_cpu_s"] + extra_cost["build_cpu_s"],
            build_wall_s=segment["build_wall_s"] + extra_cost["build_wall_s"],
            build_temp_bytes=max(segment["build_temp_bytes"], extra_cost["build_temp_bytes"]),
        )
        segment.pop("private_mib", None)
    return segments


def bind_reference(root, record, group, fit, proof):
    start = record["starting"]
    direction.bind(proof, Path(root) / start["folder"] / "run.json", start["report"])
    seed = record["contract"]["seed"]
    if group in ("enrich", "leaf"):
        direction.bind(
            proof, Path(root) / fit.pair.BASE / "fit/joint" / str(seed) / "run.json", record["contract"]["joint"]
        )
    else:
        for name in ("joint", "grouped"):
            direction.bind(
                proof,
                Path(root) / fit.pair.BASE / "fit" / name / str(seed) / "run.json",
                record["sources_checked"]["release"][name],
            )


def add_run(tables, proof, folder, record, stamp, phase, group, mode, seed, control_digest):
    if phase == "fit":
        stage.add_epochs(tables, record, mode, seed, stamp, epochs(record, group, mode, seed))
    else:
        stage.append_run(tables, record, mode, seed, stamp)
    row = tables["runs"][-1]
    segments = process_costs(folder, record, stamp, group, phase, proof)
    verify(len(segments) == row["resumed"] + 1, "one row per actual retained process")
    direction.bind(proof, folder / "complete.json", sha(folder / "complete.json"))
    checkpoints = record.get("checkpoints", {})
    initial = checkpoints.get("0", record["initial"])
    final = checkpoints.get("232" if phase == "fit" else "0")
    if final is not None:
        direction.bind(proof, folder / final["file"], final["sha"])
        direction.bind(proof, folder / final["optimizer"], final["optimizer_sha"])
    private = [r["peak_private_mib"] for r in segments if r["peak_private_mib"] is not None]
    contract = record["contract"]
    row.update(
        group=group,
        phase=phase,
        git=record["git"],
        parameters=record["parameters"],
        protocol=contract["protocol"],
        control_report=control_digest,
        schedule=contract["schedule"],
        starting_report=record["starting"]["report"],
        starting_weights=record["starting"]["weights"],
        initial_weights=initial["sha"],
        initial_optimizer=initial["optimizer_sha"],
        final_weights=final["sha"] if final else None,
        final_optimizer=final["optimizer_sha"] if final else None,
        years=row["days"] // 365,
        examples=row["steps"] * len(ARMS),
        core_hours=row["cpu_s"] / 3600,
        **{
            k: fsum(s[k] for s in segments)
            for k in (
                "build_cpu_s",
                "build_wall_s",
                "main_build_cpu_s",
                "main_build_wall_s",
                "reference_build_cpu_s",
                "reference_build_wall_s",
            )
        },
        build_temp_bytes=max(s["build_temp_bytes"] for s in segments),
        peak_private_mib=max(private) if private else None,
        setup_cpu_s=fsum(s["setup_cpu_s"] for s in segments)
        if all(s["setup_cpu_s"] is not None for s in segments)
        else None,
        final_entries=segments[-1]["entries"],
        final_bytes=segments[-1]["bytes"],
        retained_entries=sum(s["entries"] for s in segments),
        retained_bytes=sum(s["bytes"] for s in segments),
        **{
            k: contract.get(k)
            for k in ("joint", "reference", "selection", "teacher", "verification", "exposure", "expansion")
        },
    )
    tables["processes"].extend(dict(group=group, phase=phase, mode=mode, seed=seed, **s) for s in segments)


def collect(root, ident, group, fit):
    tables, proof = dict(runs=[], epochs=[], checks=[], processes=[]), {}
    protocol_sha = protocol(group, fit)
    common_inputs = None
    for seed in SEEDS:
        prepared = []
        for mode in GROUPS[group]:
            folder = fit_path(root, group, fit, mode, seed)
            record = fit.verify_fit(root, folder)
            stamp = sha(folder / "run.json")
            contract = record["contract"]
            verify(
                read_json(folder / "complete.json") == dict(run=stamp, updates=232)
                and record["runtime"] == ident
                and record["source"] == scripts(fit.SOURCES)
                and contract["protocol"] == protocol_sha
                and contract["seed"] == seed
                and not (folder / "failure.json").exists(),
                "verified and sealed final trial fit",
            )
            prepared.append((mode, folder, record, stamp))
            if group == "enrich":
                linkage = {k: contract[k] for k in ("selection", "teacher", "verification", "rotated_sites")}
                verify(common_inputs is None or common_inputs == linkage, "B23 shared teacher receipts")
                common_inputs = linkage
            bind_reference(root, record, group, fit, proof)
        models = [r for _, _, r, _ in prepared]
        check_models(models, group)
        control_path = fit.location(root, "control", seed)
        control_stamp = models[0]["contract"]["control_report"]
        control = read_json(control_path / "run.json", control_stamp)
        verify(
            read_json(control_path / "complete.json") == dict(run=control_stamp)
            and not (control_path / "failure.json").exists(),
            "shared control is sealed",
        )
        for model in models:
            verify(model["contract"]["control_report"] == control_stamp, "identical same-seed control digest")
            control_identity(control, model, group, protocol_sha, ident)
        add_run(tables, proof, control_path, control, control_stamp, "control", group, "control", seed, control_stamp)
        tables["checks"].extend(control_rows(group, control, seed))
        for mode, folder, record, stamp in prepared:
            add_run(tables, proof, folder, record, stamp, "fit", group, mode, seed, control_stamp)
    verify(
        len(tables["runs"]) == len(SEEDS) * (len(GROUPS[group]) + 1)
        and len(tables["epochs"]) == len(SEEDS) * len(GROUPS[group]) * EPOCHS
        and len({(r["phase"], r["mode"], r["seed"]) for r in tables["runs"]}) == len(tables["runs"]),
        "complete trial cost grid with one control per seed",
    )
    return tables, proof


def totals(rows):
    output = {}
    for phase in ("control", "fit"):
        values = [r for r in rows if r["phase"] == phase]
        private = [r["peak_private_mib"] for r in values if r["peak_private_mib"] is not None]
        output[phase] = dict(
            runs=len(values),
            steps=sum(r["steps"] for r in values),
            arm_years=sum(r["years"] for r in values),
            cpu_s=fsum(r["cpu_s"] for r in values),
            wall_s=fsum(r["wall_s"] for r in values),
            core_hours=fsum(r["cpu_s"] for r in values) / 3600,
            peak_mib=max(r["peak_mib"] for r in values),
            peak_private_mib=max(private) if private else None,
            build_cpu_s=fsum(r["build_cpu_s"] for r in values),
            retained_entries=sum(r["retained_entries"] for r in values),
            retained_bytes=sum(r["retained_bytes"] for r in values),
        )
    output["known_cpu_s"] = output["control"]["cpu_s"] + output["fit"]["cpu_s"]
    output["known_core_hours"] = output["known_cpu_s"] / 3600
    return output


def run(args):
    start, wall = process_time(), perf_counter()
    fit = module_for(args.group)
    proc, ident = runtime(args)
    tree = worktree_identity()
    verify(
        args.root.resolve() == ROOT.resolve()
        and args.output.resolve() == output_path(args.root, args.group).resolve()
        and not args.output.exists()
        and proc.cpu_affinity() == [args.cpu]
        and all(os.getenv(k) == v for k, v in ENV.items()),
        "registered local trial cost scope",
    )
    source = scripts(source_ids(fit))
    tables, proof = collect(args.root, ident, args.group, fit)
    verify(
        source == scripts(source_ids(fit)) and all(sha(Path(p)) == d for p, d in proof.items()),
        "trial cost source or receipt changed",
    )
    args.output.mkdir(parents=True, exist_ok=False)
    files = {
        k: bridge_report.save(args.output / f"BRIDGE_{args.group.upper()}_COST_{k.upper()}.tsv", v)
        for k, v in tables.items()
    }
    record = dict(
        **identity(args),
        worktree=tree,
        runtime=ident,
        source=source,
        protocol=protocol(args.group, fit),
        group=args.group,
        inputs=proof,
        totals=totals(tables["runs"]),
        files=files,
        cpu_s=process_time() - start,
        wall_s=perf_counter() - wall,
        peak_mib=proc.memory_info().peak_wset / 2**20,
        peak_private_mib=proc.memory_info().peak_pagefile / 2**20,
    )
    write(args.output / "run.json", record)
    verify(
        all(
            sha(args.output / f"BRIDGE_{args.group.upper()}_COST_{k.upper()}.tsv") == v["sha"] for k, v in files.items()
        ),
        "trial output table seal",
    )
    write(args.output / "complete.json", dict(run=sha(args.output / "run.json")))
    return record


if __name__ == "__main__":
    run(cli)
