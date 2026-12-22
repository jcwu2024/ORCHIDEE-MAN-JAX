"""Read-only cost, control and exposure summaries for the six registered B27b fits."""

import argparse
import os
from collections import Counter
from math import fsum, isfinite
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
    for name in ("root", "cache", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--cpu", type=int, required=True)
    return parser.parse_args(argv)


if __name__ == "__main__":
    import psutil

    cli = options()
    os.environ.update(ENV)
    psutil.Process().cpu_affinity([cli.cpu])

# ruff: noqa: E402
from . import bridge_coverage_fit as fit
from . import bridge_trial_cost as trial
from .compact_audit import read_json, sha
from .confirm_inputs import worktree_identity
from .delivery_capture import verify
from .fit_horizon import write
from .fit_water import identity, scripts
from .memory_inputs import runtime

SEEDS = fit.pair.SEEDS
FACTORS = (("ordinary", 1.0), ("middle", fit.MID), ("high", fit.high.HIGH))


def exposure_epochs(record, mode, seed, original, selected):
    """Validate site parity, actual annual concentrations, and all arm-year denominators."""
    c, history = record["contract"], record["history"]
    years = c["years"]
    tasks = [(r["epoch"], [tuple(e["key"]) for e in r["examples"]]) for r in history]
    expected = 2460 if mode == "high8" else 3540
    verify(
        len(history) == record["completed"] == c["updates"] == 232
        and c["seed"] == seed
        and c["total_years"] == 4 * expected
        and c["rotated_sites"] == list(selected)
        and [r["step"] for r in history] == list(range(1, 233))
        and tasks == fit.pair.obj.schedule(years, seed)
        and c["schedule"] == fit.pair.parents.digest(tasks),
        "B27 complete ordered training history",
    )
    planned = fit.schedule(mode, years, tasks, original, selected)
    verify(c["exposure"] == fit.pair.parents.digest(planned), "B27 training exposure seal")
    for row, (_, site, factor) in zip(history, planned, strict=True):
        co2 = row["co2"]
        actual, ordinary = co2["actual"], co2["original"]
        verify(
            row["factor"] == co2["factor"] == factor
            and co2["network"] == co2["physical"]
            and co2["other_operands_equal"] is True
            and len(actual) == len(ordinary) == years[site]
            and all(isfinite(a) and a > 0 and a == b * factor for a, b in zip(actual, ordinary, strict=True)),
            "B27 changed concentration or operands",
        )
    entries = []
    for epoch in range(1, 5):
        rows = [r for r in history if r["epoch"] == epoch]
        counts = trial.exposure(rows, years)
        base = trial.long_epoch(rows, epoch, mode, seed, expected)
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
        for label, factor in FACTORS:
            subset = [r for r in rows if r["factor"] == factor]
            actual = [a for r in subset for a in r["co2"]["actual"]]
            base.update(
                {
                    label + "_stations": len(subset),
                    label + "_examples": len(subset) * len(fit.SLOTS),
                    label + "_arm_years": len(actual) * len(fit.SLOTS),
                    label + "_co2_min": min(actual) if actual else None,
                    label + "_co2_max": max(actual) if actual else None,
                }
            )
        entries.append(base)
    factors = Counter(r["factor"] for r in history)
    expected_factors = {1.0: 184, fit.high.HIGH: 48}
    if mode == "blend20":
        expected_factors = {1.0: 184, fit.MID: 24, fit.high.HIGH: 24}
    verify(factors == expected_factors and sum(r["years"] for r in entries) == 4 * expected, "B27 exposure totals")
    return entries


def control_rows(control, model, mode, seed, stamp):
    c = model["contract"]
    verify(
        control["contract"] == dict(c, control=True, control_report=None)
        and control["control"] is True
        and model["control"] is False
        and all(
            control[k] == model[k]
            for k in ("phase", "rotation", "runtime", "source", "physics", "network", "starting", "initial")
        )
        and set(control["checkpoints"]) == {"0"}
        and all(control["checkpoints"]["0"][k] == v for k, v in model["initial"].items()),
        "B27 distinct matched control identity",
    )
    fit.validate(control["checks"], model)
    rows = []
    for name, r in control["checks"].items():
        verify(
            all(isfinite(r[t][k]) and r[t][k] >= 0 for t in ("reference", "execution") for k in ("cpu_s", "wall_s")),
            "B27 control time",
        )
        rows.append(
            dict(
                mode=mode,
                seed=seed,
                report=stamp,
                comparison=name,
                site=r["site"],
                years=r["years"],
                arms=len(r["keys"]),
                factor=r["factor"],
                type=r["type"],
                co2_min=min(r["co2"]["actual"]),
                co2_max=max(r["co2"]["actual"]),
                chargeable=False,
                **{k: r[k] for k in ("max_abs", "discrete_equal", "norm", "update", "cotangent_norm", "base_repeat")},
                **{f"error_{k}": v for k, v in r["errors"].items()},
                **{f"{t}_{k}": r[t][k] for t in ("reference", "execution") for k in ("cpu_s", "wall_s")},
            )
        )
    return rows


def bind_complete(proof, path, stamp, **fields):
    file = path / "complete.json"
    digest = sha(file)
    expected = dict(run=stamp, **fields)
    verify(read_json(file, digest) == expected and not (path / "failure.json").exists(), "B27 sealed run")
    trial.direction.bind(proof, file, digest)


def bind_checkpoint(proof, path, checkpoint):
    trial.direction.bind(proof, path / checkpoint["file"], checkpoint["sha"])
    trial.direction.bind(proof, path / checkpoint["optimizer"], checkpoint["optimizer_sha"])


def bind_teacher(root, reference, contract, proof):
    """Bind the exact teacher and independent verification already checked by verify_fit."""
    path = reference.folder_of(root)
    teacher, stamp = trial.direction.read(path / "run.json", proof, contract["teacher"])
    bind_complete(proof, path, stamp, sites=len(teacher["sites"]))
    trial.direction.bind(proof, path / "contract.json", teacher["contract"])
    attempts = sorted((path / "verification").glob("attempt-*/complete.json"))
    verify(bool(attempts), "B27 missing independent teacher verification")
    check_path = attempts[0].parent
    check, mark = trial.direction.read(check_path / "run.json", proof, contract["verification"])
    bind_complete(proof, check_path, mark, sites=len(teacher["sites"]))
    verify(
        check["teacher"] == stamp
        and check["contract"] == teacher["contract"]
        and check["selection"] == teacher["selection"] == contract["selection"],
        "B27 original teacher and verification linkage",
    )


def bind_prior(root, model, mode, seed, proof):
    """Historical parent and controls are proof inputs only; they incur no new costs."""
    c = model["contract"]
    path = fit.high.location(root, "control", seed)
    previous, stamp = trial.direction.read(path / "run.json", proof, c["b23_control"])
    bind_complete(proof, path, stamp)
    pc = previous["contract"]
    verify(
        previous["control"] is True
        and pc["seed"] == seed
        and pc["protocol"] == fit.high.PLAN_SHA
        and all(pc[k] == c[k] for k in ("selection", "teacher", "verification", "schedule"))
        and previous["runtime"] == model["runtime"]
        and previous["source"] == scripts(fit.high.SOURCES),
        "B27 B23 control provenance",
    )
    bind_checkpoint(proof, path, previous["checkpoints"]["0"])
    bind_teacher(root, fit.high.teacher, c, proof)
    selection_path = Path(root) / fit.high.teacher.plan.BASE / "selection"
    selection, stamp_selection = trial.direction.read(selection_path / "run.json", proof, c["selection"])
    bind_complete(proof, selection_path, stamp_selection, new=46, diagnostic=8, fit=38)
    verify(selection["fit"] == pc["rotated_sites"], "B27 original 38-site ordinal")
    if mode == "high8":
        verify(c["prior_control"] == stamp and previous["starting"] == model["starting"], "B27 high8 starting control")
        trial.bind_reference(root, model, "enrich", fit.high, proof)
    else:
        path = fit.expanded.location(root, "control", seed)
        larger, stamp = trial.direction.read(path / "run.json", proof, c["prior_control"])
        bind_complete(proof, path, stamp)
        verify(
            larger["control"] is True
            and larger["starting"] == model["starting"]
            and larger["sources_checked"] == model["sources_checked"]
            and larger["runtime"] == model["runtime"]
            and larger["contract"]["seed"] == seed
            and larger["contract"]["protocol"] == fit.expanded.PLAN_SHA
            and larger["source"] == scripts(fit.expanded.SOURCES),
            "B27 B25 starting control",
        )
        trial.bind_reference(root, model, "combined", fit.expanded, proof)
    if mode == "blend20":
        from . import bridge_coverage_reference as reference

        bind_teacher(root, reference, c["intermediate"], proof)
    start = model["starting"]
    path = Path(root) / start["folder"]
    parent, stamp = trial.direction.read(path / "run.json", proof, start["report"])
    bind_complete(proof, path, stamp, updates=parent["completed"])
    ck = parent["checkpoints"][str(start["step"])]
    verify(ck["sha"] == start["weights"], "B27 pretraining weights")
    bind_checkpoint(proof, path, ck)
    return pc["rotated_sites"]


def add_run(tables, proof, path, record, stamp, phase, mode, seed, epochs, control_stamp):
    if phase == "fit":
        trial.stage.add_epochs(tables, record, mode, seed, stamp, epochs)
    else:
        trial.stage.append_run(tables, record, mode, seed, stamp)
    row = tables["runs"][-1]
    segments = trial.process_costs(path, record, stamp, "coverage", phase, proof)
    verify(len(segments) == row["resumed"] + 1, "B27 retained process accounting")
    bind_complete(proof, path, stamp, **({"updates": 232} if phase == "fit" else {}))
    initial = record["checkpoints"]["0"]
    final = record["checkpoints"]["232" if phase == "fit" else "0"]
    for ck in (initial, final):
        bind_checkpoint(proof, path, ck)
    private = [s["peak_private_mib"] for s in segments]
    verify(all(v is not None for v in private), "B27 recorded private memory")
    c = record["contract"]
    row.update(
        group="coverage",
        phase=phase,
        git=record["git"],
        parameters=record["parameters"],
        source=fit.pair.parents.digest(record["source"]),
        control_report=control_stamp,
        starting_report=record["starting"]["report"],
        starting_weights=record["starting"]["weights"],
        initial_weights=initial["sha"],
        initial_optimizer=initial["optimizer_sha"],
        final_weights=final["sha"],
        final_optimizer=final["optimizer_sha"],
        years=row["days"] // 365,
        examples=row["steps"] * len(fit.SLOTS),
        core_hours=row["cpu_s"] / 3600,
        peak_private_mib=max(private),
        build_temp_bytes=max(s["build_temp_bytes"] for s in segments),
        setup_cpu_s=fsum(s["setup_cpu_s"] for s in segments)
        if all(s["setup_cpu_s"] is not None for s in segments)
        else None,
        final_entries=segments[-1]["entries"],
        final_bytes=segments[-1]["bytes"],
        retained_entries=sum(s["entries"] for s in segments),
        retained_bytes=sum(s["bytes"] for s in segments),
        **{
            key: fsum(s[key] for s in segments)
            for key in (
                "build_cpu_s",
                "build_wall_s",
                "main_build_cpu_s",
                "main_build_wall_s",
                "reference_build_cpu_s",
                "reference_build_wall_s",
            )
        },
        **{
            key: c.get(key)
            for key in (
                "protocol",
                "prior_protocol",
                "prior_control",
                "b23_control",
                "schedule",
                "joint",
                "reference",
                "selection",
                "teacher",
                "verification",
                "exposure",
            )
        },
    )
    intermediate = c.get("intermediate") or {}
    row.update(
        intermediate_teacher=intermediate.get("teacher"), intermediate_verification=intermediate.get("verification")
    )
    for label, _ in FACTORS:
        for suffix in ("stations", "examples", "arm_years"):
            field = f"{label}_{suffix}"
            row[field] = sum(e[field] for e in epochs)
    tables["processes"].extend(dict(group="coverage", phase=phase, mode=mode, seed=seed, **s) for s in segments)


def match_same_seed(models):
    short, high, blend = models
    contracts = [m["contract"] for m in models]
    for k in ("schedule", "rotated_sites", "selection", "teacher", "verification", "b23_control", "coefficients"):
        verify(all(c[k] == contracts[0][k] for c in contracts), ("B27 same-seed common contract", k))
    verify(contracts[0]["exposure"] == contracts[1]["exposure"], "B27 same high concentration schedule")
    for k in ("starting", "initial", "network", "roster", "sources_checked", "arms", "rate", "batch", "epochs"):
        verify(high[k] == blend[k], ("B27 expanded starting state", k))
    for k in ("years", "inputs", "total_years", "prior_control", "reference", "updates", "normalization_years"):
        verify(contracts[1][k] == contracts[2][k], ("B27 expanded matching contract", k))
    verify(
        short["contract"]["intermediate"] is None and high["contract"]["intermediate"] is None, "B27 high-only source"
    )
    verify(blend["contract"]["intermediate"]["all_admitted"] is True, "B27 middle forcing source")


def collect(root, ident):
    tables, proof = dict(runs=[], epochs=[], checks=[], processes=[]), {}
    selected = fit.sites()
    common = None
    for seed in SEEDS:
        models = []
        for mode in fit.MODES:
            path = fit.location(root, mode, seed)
            model = fit.verify_fit(root, path)
            stamp = sha(path / "run.json")
            c = model["contract"]
            files = (*fit.SOURCES, "bridge_coverage_reference") if mode == "blend20" else fit.SOURCES
            verify(
                model["runtime"] == ident
                and model["source"] == scripts(files)
                and c["protocol"] == fit.PLAN_SHA
                and c["teacher"] == fit.TEACHER
                and c["verification"] == fit.VERIFIED,
                "B27 sealed fit identity",
            )
            original = bind_prior(root, model, mode, seed, proof)
            linked = (c["selection"], c["teacher"], c["verification"], original, c["rotated_sites"])
            verify(common is None or common == linked, "B27 common original and supplemental roster")
            common = linked
            epochs = exposure_epochs(model, mode, seed, original, selected)
            control_path = fit.location(root, mode, seed, control=True)
            control, control_stamp = trial.direction.read(control_path / "run.json", proof, c["control_report"])
            tables["checks"].extend(control_rows(control, model, mode, seed, control_stamp))
            add_run(tables, proof, control_path, control, control_stamp, "control", mode, seed, [], control_stamp)
            add_run(tables, proof, path, model, stamp, "fit", mode, seed, epochs, control_stamp)
            models.append(model)
        match_same_seed(models)
    verify(
        tuple(len(tables[k]) for k in ("runs", "epochs", "checks")) == (12, 24, 24)
        and len({(r["phase"], r["mode"], r["seed"]) for r in tables["runs"]}) == 12
        and len({r["report"] for r in tables["runs"] if r["phase"] == "control"}) == 6,
        "B27 six separate fit/control pairs",
    )
    return tables, proof


def run(args):
    start, wall = process_time(), perf_counter()
    proc, ident = runtime(args)
    tree = worktree_identity()
    verify(
        args.root.resolve() == trial.ROOT.resolve()
        and args.output.resolve() == (args.root / fit.BASE / "budget/fit").resolve()
        and not args.output.exists()
        and proc.cpu_affinity() == [args.cpu]
        and all(os.getenv(k) == v for k, v in ENV.items()),
        "registered B27 local cost scope",
    )
    ids = (*trial.source_ids(fit), "bridge_coverage_reference", "bridge_coverage_cost")
    source = scripts(ids)
    verify(sha(fit.PLAN) == fit.PLAN_SHA, "B27 protocol")
    tables, proof = collect(args.root, ident)
    verify(source == scripts(ids) and all(sha(Path(p)) == d for p, d in proof.items()), "B27 cost inputs changed")
    args.output.mkdir(parents=True, exist_ok=False)
    files = {
        k: trial.bridge_report.save(args.output / f"BRIDGE_COVERAGE_COST_{k.upper()}.tsv", v) for k, v in tables.items()
    }
    record = dict(
        **identity(args),
        worktree=tree,
        runtime=ident,
        source=source,
        protocol=fit.PLAN_SHA,
        group="coverage",
        inputs=proof,
        totals=trial.totals(tables["runs"]),
        files=files,
        cpu_s=process_time() - start,
        wall_s=perf_counter() - wall,
        peak_mib=proc.memory_info().peak_wset / 2**20,
        peak_private_mib=proc.memory_info().peak_pagefile / 2**20,
    )
    write(args.output / "run.json", record)
    verify(
        all(sha(args.output / f"BRIDGE_COVERAGE_COST_{k.upper()}.tsv") == v["sha"] for k, v in files.items()),
        "B27 table seal",
    )
    write(args.output / "complete.json", dict(run=sha(args.output / "run.json")))
    return record


if __name__ == "__main__":
    run(cli)
