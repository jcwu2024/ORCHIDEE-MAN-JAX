"""Compare autonomous B5 forecasts on complete, matched station/parameter records."""

import argparse
from itertools import product
from pathlib import Path
from statistics import mean
from time import perf_counter, process_time

from . import bridge_fit_process as proc
from . import bridge_report as audit
from . import bridge_train as fit
from .delivery_capture import verify
from .fit_horizon import write
from .fit_water import scripts

SOURCES = proc.SOURCES + ("bridge_report", "bridge_process_summary")
BASELINE = "extended"
PATH_FIELDS = (
    "root_support_miss",
    "root_support_missing",
    "root_support_extra",
    "root_tv",
    "light_switch_rate",
    "profile_switch_rate",
)
LEVEL_FIELDS = (
    "shumdiag_mae",
    "stempdiag_mae",
    "growth_mae",
    "GPP_mae",
    "GPP_bias",
    "Ra_mae",
    "Ra_bias",
    "AGB_mae",
    "BGB_mae",
)
RESPONSE_FIELDS = tuple(
    v + "_" + name
    for v in audit.RESPONSE_VARS
    for name in ("physical", "predicted", "error", "physical_abs", "predicted_abs", "error_abs")
)
LIGHT = ("h_mae", "h_bias", "q_mae", "q_bias")


def light_values(bins, n):
    """Each bin summarizes the illuminated part of one clock quarter."""
    verify(n > 0 and sum(b["steps"] for b in bins) == n, "daylight denominator")
    usable = [b for b in bins if b["steps"]]
    return {name: sum(b[name] * b["steps"] for b in usable) / n for name in LIGHT}


def process_fields(tables):
    """Return one value per complete site, five levels and four perturbations."""
    levels, changes, scores = {}, {}, {}
    for k, row in tables["supply"].items():
        level = tables["targets"][(*k, "level")]
        records = [tables["periods"][(*k, "clock", b)] for b in audit.PERIODS["clock"]]
        lit = light_values(records, row["light_steps"])
        joint = [tables["periods"][(*k, "joint", b)] for b in audit.PERIODS["joint"]]
        for name, v in light_values(joint, row["light_steps"]).items():
            audit.close(v, lit[name], "inlet partition consistency")
        levels[k] = {**lit, **{k: row[k] for k in PATH_FIELDS}, **{k: level[k] for k in LEVEL_FIELDS}}
    for k, row in tables["response"].items():
        changes[k] = {f: row[f] for f in RESPONSE_FIELDS}
    for k, row in tables["scores"].items():
        x = {name: row[name] for name in ("A", "D")}
        for parts, arms, fields, prefix in (
            (levels, audit.ARMS, LIGHT + PATH_FIELDS + LEVEL_FIELDS, ""),
            (changes, audit.ARMS[1:], RESPONSE_FIELDS, "response_"),
        ):
            for field in fields:
                x[prefix + field] = mean(parts[(*k, a)][field] for a in arms)
        scores[k] = x
    return levels, changes, scores


def read_tables(folder, manifest, origin):
    result = {}
    for name, fields in audit.TABLES.items():
        path = audit.checked(folder / (name + ".tsv"), manifest["files"][name]["sha"])
        rows = audit.read_rows(path)
        verify(len(rows) == manifest["files"][name]["count"], "metric row count")
        result[name] = audit.index([r for r in rows if (r["mode"], r["seed"]) in origin], fields)
    audit.table_invariants(result, {(*k, s, a): status for k, v in origin.items() for (s, a), status in v.items()})
    return result


def inspect_trace(folder, r, seed, label):
    verify(
        r["seed"] == seed
        and r["mode"] == label
        and len(r["sites"]) == 58
        and r["sites"] == list(r["receipts"])
        and r["physics"] == fit.replay.PHYSICS,
        "trace identity",
    )
    cases = {}
    for s in r["sites"]:
        t = audit.read_json(folder / s / "site.json", r["receipts"][s])
        verify(t["site"] == s and tuple(t["arms"]) == audit.ARMS, "trace site")
        for arm, e in t["arms"].items():
            if e["status"] == "ok":
                audit.checked(folder / s / (arm + ".npz"), e["sha"])
                verify(max(e["closure"].values()) < 1e-8 and e["last_clock"] == 140160, "forecast audit")
            else:
                verify(e["status"] == "failed" and e["reason"], "unspecified failure")
            cases[s, arm] = e["status"]
    return cases


def load(root, labels):
    base = root / fit.BASE
    m = base / "metrics"
    old = audit.read_json(m / "run.json", proc.B3)
    proof, seen, records = {}, {}, {}
    control = {}
    for seed in audit.SEEDS:
        path = base / "trace" / BASELINE / str(seed)
        o = old["evidence"][BASELINE + str(seed)]
        r = audit.read_json(path / "run.json", o["report"])
        verify(r["checkpoint"]["report"] == audit.CHECKPOINTS[BASELINE, seed], "baseline identity")
        records[seed] = r
        seen[BASELINE, seed] = inspect_trace(path, r, seed, BASELINE)
        proof[f"{BASELINE}/{seed}"] = o["report"]
        control[seed] = proc.control_receipt(root, seed)
    tables = read_tables(m, old, seen)
    for label, seed in product(labels, audit.SEEDS):
        path = base / "process" / label / str(seed)
        r, digest = proc.sealed(path, label, seed)
        prior = records[seed]
        fit_folder = root / r["checkpoint"]["folder"]
        training = audit.read_json(fit_folder / "run.json", r["checkpoint"]["report"])
        verify(
            r["selection"] == prior["selection"]
            and r["sites"] == prior["sites"]
            and r["runtime"] == prior["runtime"]
            and r["control"] == control[seed]
            and r["checkpoint"]["start"] == prior["checkpoint"]["start"]
            and r["checkpoint"]["network"] == prior["checkpoint"]["network"]
            and r["checkpoint"]["weights"] == training["checkpoints"]["1450"]["sha"]
            and training["objective"] == label
            and training["contract"]["original_fit"] == prior["checkpoint"]["report"]
            and training["contract"]["protocol"] == fit.PLAN_SHA,
            "different paired conditions",
        )
        proof[f"{label}/{seed}"] = digest
        entry = {(label, seed): inspect_trace(path, r, seed, label)}
        current = read_tables(path, r, entry)
        for name, rows in current.items():
            verify(not tables[name].keys() & rows.keys(), "duplicate metric")
            tables[name].update(rows)
    sites = records[43]["sites"]
    verify(sites == records[71]["sites"] and len(set(sites)) == 58, "site lists")
    return tables, sites, proof


def paired(scores, sites, labels):
    """Compare only common complete five-arm sites. Both seeds must be available for pooled rows."""
    rows = []
    for group in ("all58", "long8", "other50"):
        domain = [s for s in sites if group == "all58" or audit.cohort(s) == group]
        for seeds in ((43,), (71,), audit.SEEDS):
            keys = [s for s in domain if all((m, i, s) in scores for m, i in product(labels, seeds))]
            for field in next(iter(scores.values())):
                data = {m: [mean(scores[m, i, s][field] for i in seeds) for s in keys] for m in labels}
                row = dict(
                    cohort=group,
                    seed="both" if len(seeds) == 2 else seeds[0],
                    metric=field,
                    expected=len(domain),
                    n=len(keys),
                    missing=",".join(s for s in domain if s not in keys),
                )
                for label, v in data.items():
                    row[label] = mean(v) if v else None
                    if label != BASELINE:
                        delta = [b - a for a, b in zip(data[BASELINE], v, strict=True)]
                        row[label + "_minus_baseline"] = mean(delta) if delta else None
                        row[label + "_lower"] = sum(x < 0 for x in delta)
                        row[label + "_higher"] = sum(x > 0 for x in delta)
                if set(fit.MODES) <= set(labels):
                    row["interaction"] = row["both"] - row["water"] - row["humidity"] + row[BASELINE] if keys else None
                rows.append(row)
    return rows


def by_arm(parts, keep):
    rows = []
    for (mode, seed, site, arm), values in parts.items():
        if (mode, seed, site) in keep:
            rows.append(dict(mode=mode, seed=seed, site=site, arm=arm, cohort=audit.cohort(site), **values))
    return rows


def summarize(tables, sites, labels):
    levels, changes, scores = process_fields(tables)
    modes = (BASELINE, *labels)
    common = {
        (mode, seed, site)
        for site in sites
        if all((m, i, site) in scores for m, i in product(modes, audit.SEEDS))
        for mode, seed in product(modes, audit.SEEDS)
    }
    outcome = {
        "PAIRS": paired(scores, sites, modes),
        "SITES": [
            dict(
                mode=m,
                seed=i,
                site=s,
                cohort=audit.cohort(s),
                complete=(m, i, s) in scores,
                **scores.get((m, i, s), {}),
            )
            for m, i, s in product(modes, audit.SEEDS, sites)
        ],
    }
    if common:
        outcome["LEVELS"] = audit.aggregate(by_arm(levels, common))
        outcome["RESPONSE"] = audit.response_summary(by_arm(changes, common))
    if tables["failures"]:
        outcome["FAILURES"] = list(tables["failures"].values())
    return outcome


def run(args):
    import psutil

    proc_id = psutil.Process()
    proc_id.cpu_affinity([args.cpu])
    cpu, wall = process_time(), perf_counter()
    verify(len(set(args.objectives)) == len(args.objectives), "duplicate objectives")
    source = scripts(SOURCES)
    root = args.root.resolve()
    tables, sites, proof = load(root, args.objectives)
    reports = summarize(tables, sites, args.objectives)
    args.output.mkdir(parents=True, exist_ok=False)
    files = {
        name: audit.save(args.output / ("BRIDGE_PROCESS_" + name + ".tsv"), rows) for name, rows in reports.items()
    }
    verify(scripts(SOURCES) == source, "source changed")
    result = dict(
        source=source,
        protocol=fit.PLAN_SHA,
        historical=proc.B3,
        evidence=proof,
        objectives=args.objectives,
        files=files,
        cpu=args.cpu,
        cpu_s=process_time() - cpu,
        wall_s=perf_counter() - wall,
        peak_mib=proc_id.memory_info().peak_wset / 2**20,
    )
    write(args.output / "run.json", result)
    write(args.output / "complete.json", dict(run=audit.digest(args.output / "run.json")))
    print(files, result["cpu_s"], flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "output"):
        cli.add_argument("--" + k, type=Path, required=True)
    cli.add_argument("--cpu", type=int, required=True)
    cli.add_argument("--objectives", choices=fit.MODES, nargs="*", default=list(fit.MODES))
    run(cli.parse_args())
