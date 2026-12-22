"""Paired ordinary six-year M48 process readback on the frozen B15a station groups."""

import argparse
import csv
import math
import os
import re
from itertools import product
from pathlib import Path
from statistics import mean
from time import perf_counter, process_time

ENV = dict(
    PJRT_NPROC="1",
    JAX_ENABLE_X64="1",
    JAX_PLATFORMS="cpu",
    OMP_NUM_THREADS="1",
    OPENBLAS_NUM_THREADS="1",
    MKL_NUM_THREADS="1",
)


def options():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "cache", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--cpu", type=int, required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--baseline", required=True)
    return parser.parse_args()


# ruff: noqa: E402
if __name__ == "__main__":
    import psutil

    args = options()
    os.environ.update(ENV)
    psutil.Process().cpu_affinity([args.cpu])

from . import bridge_expand as study
from . import bridge_expand_data as expansion
from . import bridge_pair_process_summary as b10
from . import bridge_report as audit
from . import bridge_trial_process as process
from .compact_audit import read_json, sha
from .delivery_capture import verify
from .fit_horizon import write
from .fit_water import identity, scripts
from .memory_inputs import runtime

BASE = process.BASE
SEEDS = process.SEEDS
PLAN = Path(__file__).with_name("BRIDGE_EXPAND_PROCESS_PROTOCOL.md")
PLAN_SHA = "2c7123461d81ec04be6b027b36c5c406e7f64520ef4e7d061227c10e08a5b747"
LEGACY = {"historical": "extended", "joint": "joint"}
PRIMARY = ("h_mae", "response_supply_error_abs")
PHYSICAL = tuple(f"response_{v}_{m}" for v in audit.RESPONSE_VARS for m in ("physical", "physical_abs"))
ZERO = "h_zero_response_mae"
ZERO_DELTA = "h_response_minus_zero"
IDENTIFIERS = ("mode", "seed", "site", "cohort", "complete", "training_years")
GROUP_COUNTS = dict(all58=58, original8=8, new12=12, transfer4=4, other34=34)


def location(root, name, baseline):
    verify(
        name != baseline and all(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", s) is not None for s in (name, baseline)),
        "distinct registered water comparison names",
    )
    return Path(root) / BASE / name / "water" / baseline


def source_ids():
    return process.source_ids() | scripts((*study.SOURCES, "bridge_expand_data", "bridge_trial_water"))


def station_groups(sites, original, additions, transfers):
    sets = list(map(set, (sites, original, additions, transfers)))
    whole, old, new, transfer = sets
    verify(
        len(whole) == len(sites) == 58
        and len(old) == len(original) == 8
        and len(new) == len(additions) == 12
        and len(transfer) == len(transfers) == 4
        and old | new | transfer <= whole
        and len(old | new | transfer) == 24,
        "B15a disjoint fixed station groups",
    )
    result = dict(
        all58=list(sites),
        original8=[s for s in sites if s in old],
        new12=[s for s in sites if s in new],
        transfer4=[s for s in sites if s in transfer],
        other34=[s for s in sites if s not in old | new | transfer],
    )
    verify({k: len(v) for k, v in result.items()} == GROUP_COUNTS, "B15a exact station-group sizes")
    return result


def load_groups(root, sites):
    plan, digest, _ = study.plan_contract(root / study.OUTPUT)
    verify(
        digest == expansion.SELECTION
        and plan["reference"] == study.REFERENCE
        and set(plan["anchors"]) == set(audit.LONG),
        "B15a frozen selection evidence",
    )
    return station_groups(sites, plan["anchors"], plan["order"], plan["transfer"]), dict(
        expand_selection=digest, b1_selection=plan["reference"]
    )


def read_table(path, proof, fields):
    audit.checked(path, proof["sha"])
    with path.open(encoding="utf8", newline="") as stream:
        rows = list(csv.DictReader(stream, delimiter="\t"))
    verify(len(rows) == proof["count"], "sealed water-table count")
    result = {tuple(int(r[k]) if k == "seed" else r[k] for k in fields): r for r in rows}
    verify(len(result) == len(rows), "sealed water-table unique keys")
    return result


def legacy_summary(root, ident, sites):
    pair = process.pair
    folder = root / pair.BASE / "summaries" / "process_all"
    digest = read_json(folder / "complete.json")["run"]
    record = read_json(folder / "run.json", digest)
    verify(
        record["source"] == scripts(b10.SOURCES)
        and record["protocol"] == pair.PLAN_SHA
        and record["historical"] == pair.b5.B3
        and tuple(record["objectives"]) == pair.OBJECTIVES,
        "sealed original B10 process summary",
    )
    site_rows = read_table(folder / "BRIDGE_PAIR_PROCESS_SITES.tsv", record["files"]["SITES"], ("mode", "seed", "site"))
    attempts = read_table(
        folder / "BRIDGE_PAIR_PROCESS_ATTEMPTS.tsv", record["files"]["ATTEMPTS"], ("mode", "seed", "site", "arm")
    )
    verify(
        set(site_rows) == set(product(b10.MODES, SEEDS, sites))
        and set(attempts) == set(product(b10.MODES, SEEDS, sites, audit.ARMS)),
        "B10 complete sealed summary grid",
    )
    metrics = root / pair.b5.fit.BASE / "metrics"
    b3 = read_json(metrics / "run.json", record["historical"])
    verify(
        read_json(metrics / "complete.json")["run"] == record["historical"]
        and b3["protocol"] == pair.trace.PLAN_SHA
        and b3["runtime"] == ident
        and not b3["pilot"],
        "sealed historical B3 processes",
    )
    audit.checked_sources(b3["source"], Path(__file__).parent)
    return dict(path=folder, digest=digest, record=record, sites=site_rows, attempts=attempts, historical=b3)


def parse_site(row, name, mode, seed, site, years):
    verify(
        (row["mode"], int(row["seed"]), row["site"]) == (mode, seed, site)
        and row["cohort"] == audit.cohort(site)
        and row["complete"] in ("True", "False"),
        "water original station row identity",
    )
    if "training_years" in row:
        verify(int(row["training_years"]) == years, "actual training years in trial summary")
    complete = row["complete"] == "True"
    metrics = {k: float(v) if v else None for k, v in row.items() if k not in IDENTIFIERS}
    verify(all(v is None or math.isfinite(v) for v in metrics.values()), "finite trial process metrics")
    if complete:
        verify(
            all(metrics.get(k) is not None for k in (*process.REQUIRED_SCORES, *PHYSICAL)),
            "complete six-year process site metrics",
        )
        zero = metrics["response_supply_physical_abs"]
        delta = metrics["response_supply_error_abs"] - zero
        if ZERO in metrics:
            audit.close(metrics[ZERO], zero, "stored trial zero response")
            audit.close(metrics[ZERO_DELTA], delta, "stored trial error relative to zero")
        metrics.update({ZERO: zero, ZERO_DELTA: delta})
    else:
        verify(all(v is None for v in metrics.values()), "incomplete five-arm site has no aggregate scores")
        metrics.update({ZERO: None, ZERO_DELTA: None})
    return dict(
        mode=name,
        source_mode=mode,
        seed=seed,
        site=site,
        cohort=row["cohort"],
        training_years=years,
        complete=complete,
        **metrics,
    )


def check_attempts(folder, record, source_mode, name, seed, data, rows, attempts, years):
    """Bind table statuses to all original signed site receipts and six-year physical labels."""
    normalized, checked = {}, []
    for site in record["sites"]:
        row = parse_site(rows[site], name, source_mode, seed, site, years[site])
        ticket = read_json(folder / site / "site.json", record["receipts"][site])
        _, _, _, original = data.paths[(site, 6)]
        verify(
            ticket["site"] == site
            and ticket["case"] == original["case"]
            and ticket["report"] == original["report"]
            and ticket["reference"] == original["arms"]
            and tuple(ticket["arms"]) == audit.ARMS,
            "water same ordinary forecast and physical arm identity",
        )
        statuses = []
        for arm in audit.ARMS:
            saved, actual = attempts[site, arm], ticket["arms"][arm]
            verify(
                (saved["mode"], int(saved["seed"]), saved["site"], saved["arm"]) == (source_mode, seed, site, arm)
                and saved["cohort"] == audit.cohort(site)
                and saved["status"] == actual["status"]
                and actual["status"] in ("ok", "failed")
                and saved["reason"] == actual.get("reason", "")
                and (actual["status"] == "ok" or saved["reason"]),
                "water signed attempt receipt and failure reason",
            )
            if "training_years" in saved:
                verify(int(saved["training_years"]) == years[site], "water signed arm actual training years")
            statuses.append(actual["status"])
            checked.append(
                dict(
                    mode=name,
                    source_mode=source_mode,
                    seed=seed,
                    site=site,
                    arm=arm,
                    cohort=saved["cohort"],
                    training_years=years[site],
                    status=saved["status"],
                    reason=saved["reason"],
                )
            )
        verify(
            row["complete"] == all(s == "ok" for s in statuses),
            "water complete five-arm station exactly matches recorded attempts",
        )
        normalized[site] = row
    verify(len(normalized) == 58 and len(checked) == 290, "water fixed 58 × 5 ordinary denominator")
    return normalized, checked


def legacy_model(root, name, seed, ident, data, old):
    pair = process.pair
    mode = LEGACY[name]
    if name == "historical":
        folder = root / pair.b5.fit.BASE / "trace" / mode / str(seed)
        record, digest = pair.read.trace_receipt(folder, ident, data, mode, seed, False)
        b3 = old["historical"]["evidence"][mode + str(seed)]
        verify(
            b3["report"] == digest and b3["checkpoint"] == record["checkpoint"] and b3["cpu_s"] == record["cpu_s"],
            "historical B3 matched forecast",
        )
    else:
        folder = root / pair.BASE / "process" / mode / str(seed)
        record, digest = pair.sealed(folder, mode, seed)
        verify(record["control"] == old["record"]["controls"][str(seed)], "same B10 joint process control")
    verify(
        old["record"]["evidence"][f"{mode}/{seed}"] == digest
        and old["record"]["controls"][str(seed)] == pair.b5.control_receipt(root, seed),
        "B10 summary matches signed forecast and original control",
    )
    fit, meta, ck, proof = process.accepted_model(root, name, seed, ident, data)
    verify(
        all(record["checkpoint"][k] == v for k, v in ck.items()), "B10 summary forecast uses accepted same-seed weights"
    )
    rows = {s: old["sites"][mode, seed, s] for s in record["sites"]}
    attempts = {(s, a): old["attempts"][mode, seed, s, a] for s in record["sites"] for a in audit.ARMS}
    evidence = dict(
        run=digest,
        folder=str(folder),
        summary=old["digest"],
        fit=str(fit),
        checkpoint=ck,
        trial_proof=proof,
        tables={
            k: dict(**old["record"]["files"][k], path=str(old["path"] / ("BRIDGE_PAIR_PROCESS_" + k + ".tsv")))
            for k in ("SITES", "ATTEMPTS")
        },
    )
    return record, folder, meta, rows, attempts, evidence


def trial_model(root, name, seed, ident):
    folder = process.location(root, name, seed)
    record, digest = process.sealed(root, name, seed, ident)
    meta = read_json(Path(record["fit_path"]) / "run.json", record["checkpoint"]["report"])
    rows = read_table(folder / "BRIDGE_TRIAL_PROCESS_SITES.tsv", record["reports"]["SITES"], ("mode", "seed", "site"))
    attempts = read_table(
        folder / "BRIDGE_TRIAL_PROCESS_ATTEMPTS.tsv", record["reports"]["ATTEMPTS"], ("mode", "seed", "site", "arm")
    )
    verify(
        set(rows) == set(product((name,), (seed,), record["sites"]))
        and set(attempts) == set(product((name,), (seed,), record["sites"], audit.ARMS)),
        "trial sealed ordinary station and arm grid",
    )
    evidence = dict(
        run=digest,
        folder=str(folder),
        fit=record["fit_path"],
        checkpoint=record["checkpoint"],
        trial_proof=record["trial_proof"],
        tables={
            k: dict(**record["reports"][k], path=str(folder / ("BRIDGE_TRIAL_PROCESS_" + k + ".tsv")))
            for k in ("SITES", "ATTEMPTS")
        },
    )
    return (
        record,
        folder,
        meta,
        {s: rows[name, seed, s] for s in record["sites"]},
        {(s, a): attempts[name, seed, s, a] for s in record["sites"] for a in audit.ARMS},
        evidence,
    )


def load_models(root, ident, data, names, sites):
    old = legacy_summary(root, ident, sites) if set(names) & set(LEGACY) else None
    models, evidence = {}, {}
    for name, seed in product(names, SEEDS):
        model = (
            legacy_model(root, name, seed, ident, data, old) if name in LEGACY else trial_model(root, name, seed, ident)
        )
        record, folder, meta, site_rows, attempts, proof = model
        years = meta["contract"]["years"]
        verify(
            record["sites"] == sites
            and record["runtime"] == ident
            and record["selection"] == data.evidence
            and set(years) == set(sites),
            "water same 58 ordinary sites, source and runtime",
        )
        rows, checked = check_attempts(
            folder, record, LEGACY.get(name, name), name, seed, data, site_rows, attempts, years
        )
        models[name, seed] = dict(
            sites=rows,
            attempts=checked,
            years=years,
            epochs=meta["epochs"],
            total_years=meta["contract"]["total_years"],
            step=meta["completed"],
            costs={k: record.get(k) for k in ("cpu", "cpu_s", "wall_s", "peak_mib", "peak_private_mib", "git")},
        )
        evidence[f"{name}/{seed}"] = proof
    legacy = (
        dict(
            folder=str(old["path"]),
            run=old["digest"],
            historical_metrics=old["record"]["historical"],
            cpu_s=old["record"]["cpu_s"],
            wall_s=old["record"]["wall_s"],
        )
        if old
        else None
    )
    return models, evidence, legacy


def check_physical(models, sites):
    rows = []
    for site in sites:
        available = [m["sites"][site] for m in models.values() if m["sites"][site]["complete"]]
        if available:
            for other in available[1:]:
                for name in PHYSICAL:
                    audit.close(available[0][name], other[name], ("common physical response", site, name))
        rows.append(
            dict(
                site=site,
                complete_models=len(available),
                **{k: available[0][k] if available else None for k in PHYSICAL},
            )
        )
    return rows


def avg(values):
    return mean(values) if values else None


def comparisons(models, names, groups):
    baseline, candidate = names
    completed = [row for m in models.values() for row in m["sites"].values() if row["complete"]]
    metrics = (
        tuple(k for k in completed[0] if k not in (*IDENTIFIERS, "source_mode"))
        if completed
        else (*process.REQUIRED_SCORES, ZERO, ZERO_DELTA)
    )
    verify(
        all(
            set(metrics) == set(row) - set((*IDENTIFIERS, "source_mode")) and all(row[k] is not None for k in metrics)
            for row in completed
        ),
        "common B10 and trial score schema",
    )
    means, pairs, site_pairs, zero = [], [], [], []
    for group, domain in groups.items():
        for seeds in ((43,), (71,), SEEDS):
            seed = "both" if len(seeds) == 2 else seeds[0]
            header = dict(group=group, seed=seed, planned=len(domain))
            available = {
                name: [s for s in domain if all(models[name, i]["sites"][s]["complete"] for i in seeds)]
                for name in names
            }
            keep = [s for s in domain if all(s in available[m] for m in names)]

            def values(name, sites, metric):
                return [mean(models[name, i]["sites"][s][metric] for i in seeds) for s in sites]

            for metric in metrics:
                for mode, valid in available.items():
                    means.append(
                        dict(
                            **header,
                            mode=mode,
                            metric=metric,
                            n=len(valid),
                            missing=",".join(s for s in domain if s not in valid),
                            mean=avg(values(mode, valid, metric)),
                        )
                    )
                a, b = (values(m, keep, metric) for m in names)
                delta = [y - x for x, y in zip(a, b, strict=True)]
                pairs.append(
                    dict(
                        **header,
                        baseline=baseline,
                        candidate=candidate,
                        metric=metric,
                        n=len(keep),
                        baseline_complete=len(available[baseline]),
                        candidate_complete=len(available[candidate]),
                        missing=",".join(s for s in domain if s not in keep),
                        baseline_mean=avg(a),
                        candidate_mean=avg(b),
                        delta=avg(delta),
                        **b10.counts(delta),
                    )
                )
                if group == "all58":
                    site_pairs.extend(
                        dict(
                            seed=seed,
                            site=s,
                            metric=metric,
                            baseline=baseline,
                            candidate=candidate,
                            baseline_value=x,
                            candidate_value=y,
                            delta=d,
                            **{
                                f"{role}_training_years_{i}": models[m, i]["years"][s] if i in seeds else None
                                for role, m in zip(("baseline", "candidate"), names, strict=True)
                                for i in SEEDS
                            },
                        )
                        for s, x, y, d in zip(keep, a, b, delta, strict=True)
                    )
            for mode, valid in available.items():
                actual = values(mode, valid, "response_supply_error_abs")
                reference = values(mode, valid, ZERO)
                d = [a - b for a, b in zip(actual, reference, strict=True)]
                zero.append(
                    dict(
                        **header,
                        mode=mode,
                        n=len(valid),
                        missing=",".join(s for s in domain if s not in valid),
                        model_response_mae=avg(actual),
                        zero_response_mae=avg(reference),
                        delta=avg(d),
                        **b10.counts(d),
                    )
                )
    return means, pairs, site_pairs, zero


def gates(pairs):
    rows = []
    for metric, seed in product(PRIMARY, SEEDS):
        r = next(row for row in pairs if (row["group"], row["seed"], row["metric"]) == ("all58", seed, metric))
        rows.append(
            dict(**r, minimum_improved=30, passed=r["n"] == r["planned"] == 58 and r["delta"] < 0 and r["lower"] >= 30)
        )
    stable = {metric: all(r["passed"] for r in rows if r["metric"] == metric) for metric in PRIMARY}
    return rows, dict(**stable, simultaneous=all(stable.values()))


def exposures(models, groups):
    rows = []
    for (name, seed), model in models.items():
        years, epochs = model["years"], model["epochs"]
        verify(
            sum(years.values()) * len(audit.ARMS) * epochs == model["total_years"], "ordinary training exposure total"
        )
        for group, domain in groups.items():
            total = sum(years[s] for s in domain)
            rows.append(
                dict(
                    mode=name,
                    seed=seed,
                    group=group,
                    planned=len(domain),
                    six_year=sum(years[s] == 6 for s in domain),
                    twentyfour_year=sum(years[s] == 24 for s in domain),
                    mean_training_years=total / len(domain),
                    station_years=total,
                    epochs=epochs,
                    arm_years=total * len(audit.ARMS) * epochs,
                    step=model["step"],
                )
            )
    return rows


def run(args):
    cpu, wall = process_time(), perf_counter()
    proc, ident = runtime(args)
    ids = identity(args)
    process.trace.batch_parents.check_runtime(args, ids)
    root = args.root.resolve()
    verify(
        args.output.resolve() == location(root, args.name, args.baseline).resolve()
        and not args.output.exists()
        and sha(PLAN) == PLAN_SHA
        and all(os.getenv(k) == v for k, v in ENV.items()),
        "registered water comparison output",
    )
    source = source_ids()
    data = process.trace.inputs(root, ident)
    sites = [process.trace.REFERENCE] + [s for s in data.rows if s != process.trace.REFERENCE]
    groups, selection = load_groups(root, sites)
    names = args.baseline, args.name
    models, evidence, legacy = load_models(root, ident, data, names, sites)
    physical = check_physical(models, sites)
    if names == ("historical", "expand"):
        for seed in SEEDS:
            old, new = (models[m, seed]["years"] for m in names)
            verify(
                set(s for s in sites if old[s] == 24) == set(groups["original8"])
                and set(s for s in sites if new[s] == 24) == set(groups["original8"] + groups["new12"]),
                "B15a specified training exposure change",
            )
    mean_rows, pairs, paired_sites, zero = comparisons(models, names, groups)
    gate_rows, stable = gates(pairs)
    group_of = {s: g for g, members in groups.items() if g != "all58" for s in members}
    attempts = [dict(**r, group=group_of[r["site"]]) for model in models.values() for r in model["attempts"]]
    scores = [dict(**row, group=group_of[site]) for model in models.values() for site, row in model["sites"].items()]
    for r in paired_sites:
        r["group"] = group_of[r["site"]]
    costs = [dict(mode=m, seed=i, **model["costs"]) for (m, i), model in models.items()]
    tables = dict(
        MEANS=mean_rows,
        PAIRS=pairs,
        SITE_PAIRS=paired_sites,
        ZERO_RESPONSE=zero,
        PHYSICAL_RESPONSE=physical,
        GATES=gate_rows,
        EXPOSURE=exposures(models, groups),
        SITES=scores,
        ATTEMPTS=attempts,
        FAILURES=[r for r in attempts if r["status"] == "failed"],
        COST=costs,
    )
    verify(
        len(scores) == 232
        and len(attempts) == 1160
        and source_ids() == source
        and sha(PLAN) == PLAN_SHA
        and proc.cpu_affinity() == [args.cpu]
        and all(
            sha(Path(item["folder"]) / "run.json") == item["run"]
            and sha(Path(item["fit"]) / "run.json") == item["checkpoint"]["report"]
            and all(sha(Path(table["path"])) == table["sha"] for table in item["tables"].values())
            for item in evidence.values()
        )
        and sha(root / study.OUTPUT / "selection.json") == selection["expand_selection"]
        and sha(root / study.OUTPUT.parent.parent / "reference" / "selection.json") == selection["b1_selection"]
        and (legacy is None or sha(Path(legacy["folder"]) / "run.json") == legacy["run"]),
        "water unchanged input receipts and full evaluation roster",
    )
    args.output.mkdir(parents=True, exist_ok=False)
    files = {
        name: audit.save(args.output / ("BRIDGE_TRIAL_WATER_" + name + ".tsv"), rows)
        if rows
        else process.read.save(args.output / ("BRIDGE_TRIAL_WATER_" + name + ".tsv"), rows)
        for name, rows in tables.items()
    }
    memory = proc.memory_info()
    record = dict(
        **ids,
        runtime=ident,
        environment=ENV,
        source=source,
        protocol=PLAN_SHA,
        baseline=args.baseline,
        candidate=args.name,
        groups=groups,
        selection=selection,
        physical_selection=data.evidence,
        evidence=evidence,
        legacy_summary=legacy,
        stable=stable,
        files=files,
        cpu_s=process_time() - cpu,
        wall_s=perf_counter() - wall,
        peak_mib=memory.peak_wset / 2**20,
        peak_private_mib=memory.peak_pagefile / 2**20,
    )
    write(args.output / "run.json", record)
    write(args.output / "complete.json", dict(run=sha(args.output / "run.json")))
    print("complete", args.name, args.baseline, stable, record["cpu_s"], flush=True)


if __name__ == "__main__":
    run(args)
