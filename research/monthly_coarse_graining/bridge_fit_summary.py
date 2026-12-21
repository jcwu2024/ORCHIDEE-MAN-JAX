"""汇总 B5 同种子比较，按站配对并保留严格与有符号评估的各自分母。"""

import argparse
import os
from pathlib import Path
from time import perf_counter, process_time


def options(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--objective", choices=("water", "humidity", "both", "all"), default="all")
    parser.add_argument("--cpu", type=int, default=21)
    return parser.parse_args(argv)


# ruff: noqa: E402
if __name__ == "__main__":
    import psutil

    cli = options()
    os.environ.update(
        PJRT_NPROC="1",
        JAX_ENABLE_X64="1",
        JAX_PLATFORMS="cpu",
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
    )
    psutil.Process().cpu_affinity([cli.cpu])

import csv
import json
from collections import defaultdict
from hashlib import sha256
from io import StringIO
from math import isclose, isfinite
from statistics import fmean

from . import batch_assess, batch_choices, batch_compare, seed_compare, window_analysis
from . import bridge_assess as assess
from . import bridge_assess_summary as summary
from .compact_audit import sha
from .confirm_inputs import worktree_identity
from .delivery_capture import verify
from .fit_horizon import write
from .fit_water import scripts

OBJECTIVES = ("water", "humidity", "both")
SEEDS = (43, 71)
BACKENDS = summary.BACKENDS
METRICS = batch_compare.METRICS
DEV = (*assess.DEVELOPMENT, assess.DEV_FAILURE)
MAIN = assess.long.MAIN
LONG = assess.long.SITES
PLAN = Path(__file__).with_name("BRIDGE_TRAIN_PROTOCOL.md")
PLAN_SHA = "adb8a502e108fe16f31b604fd1a7a818dfc7c2dff43821f76b1c901fabf48bf9"
RAW_TABLES = ("overview", "development", "endpoints", "attempts", "choices", "terms", "work")
USED_TABLES = (*RAW_TABLES, "sites", "pairs", "decisions")


def registered(metric):
    return assess.DEVELOPMENT if metric in batch_compare.DEV_METRICS else MAIN


def number(value):
    if value in (None, ""):
        return None
    x = float(value)
    verify(isfinite(x), "nonfinite B5 metric")
    return x


def indexed(rows, fields):
    result = {tuple(r[k] for k in fields): r for r in rows}
    verify(len(result) == len(rows), f"duplicate B5 rows {fields}")
    return result


def table(path, digest, count):
    data = path.read_bytes()
    verify(sha256(data).hexdigest() == digest, f"changed B5 table {path.name}")
    rows = list(csv.DictReader(StringIO(data.decode("utf8"), newline=""), delimiter="\t"))
    verify(len(rows) == count, f"B5 row count {path.name}")
    return rows


def load_summary(base, objective, seed, *, control=False):
    """Open a sealed per-fit reduction; recheck its small tables and referenced report receipts."""
    verify(seed in SEEDS and (objective in OBJECTIVES or control and objective == "historical"), "B5 fit identity")
    folder = (
        base / "assess_control" / str(seed) / "summary"
        if control
        else base / "assess" / objective / str(seed) / "summary"
    )
    seal = json.loads((folder / "complete.json").read_bytes())
    raw = (folder / "run.json").read_bytes()
    verify(sha256(raw).hexdigest() == seal["run"], "unsealed B5 summary")
    record = json.loads(raw)
    verify(
        record["objective"] == objective
        and record["seed"] == seed
        and record["fit_kind"] == ("control" if control else "bridge")
        and record["protocol"] == batch_assess.protocol_digest()
        and record["source"] == scripts(summary.SOURCES)
        and tuple(record["development"]) == assess.DEVELOPMENT
        and tuple(record["main"]) == MAIN,
        "different B5 summary scope",
    )
    expected = assess.CONTROL[seed]
    verify(
        record["historical_fit"]["report"] == expected["fit"]
        and record["historical_fit"]["weights"] == expected["weights"]
        and record["fit"]["step"] == 1450
        and record["fit"]["network"] == record["historical_fit"]["network"] == dict(seed=seed, width=24, memory=48),
        "different B5 fit weights",
    )
    proof = {Path(p).resolve(): digest for p, digest in record["proof"].items()}
    permitted = {assess.historical_path(assess.ROOT, k, seed).resolve(): expected[k] for k in ("fit", *summary.KINDS)}
    for kind in summary.KINDS:
        path = (folder.parent / kind).resolve()
        verify(Path(record["prediction_paths"][kind]).resolve() == path and path in proof, "B5 prediction path")
        forecast = json.loads((path / "run.json").read_bytes())
        verify(
            forecast["kind"] == kind
            and forecast["objective"] == objective
            and forecast["fit_kind"] == record["fit_kind"]
            and forecast["fit"] == record["fit"],
            "different assessed checkpoint",
        )
        fit_path = Path(forecast["fit_path"]).resolve()
        verify(proof.get(fit_path) == record["fit"]["report"], "B5 fit path")
        permitted[path] = proof[path]
    if control:
        verify(fit_path == assess.historical_path(assess.ROOT, "fit", seed).resolve(), "control fit path")
    else:
        verify(fit_path.is_relative_to((base / "fit").resolve()), "B5 fit root")
    permitted[fit_path] = record["fit"]["report"]
    verify(proof == permitted, "unexpected B5 report dependency")
    for path, digest in proof.items():
        verify(
            sha(path / "run.json") == digest and json.loads((path / "complete.json").read_bytes())["run"] == digest,
            "changed B5 source report",
        )
    verify(set(seal) == {"run", *(k for k, n in record["counts"].items() if n)}, "B5 summary table seal")
    tables = {}
    for name, count in record["counts"].items():
        if count:
            rows = table(folder / f"{name}.tsv", seal[name], count)
        else:
            rows = []
        if name in USED_TABLES:
            tables[name] = rows
    verify(set(tables) == set(USED_TABLES), "missing B5 tables")
    evidence = dict(
        path=folder.relative_to(base).as_posix(),
        report=seal["run"],
        receipt=sha(folder / "complete.json"),
        fit=record["fit"],
        historical_fit=record["historical_fit"],
        tables={k: seal.get(k) for k in USED_TABLES},
    )
    return tables, evidence


def paired_metrics(tables, before_label, after_label):
    sites = indexed(tables["sites"], ("backend", "metric", "site"))
    dev = indexed(tables["development"], ("objective", "backend", "site"))
    long = indexed(tables["endpoints"], ("objective", "backend", "site"))
    verify(
        set(dev) == {(label, b, s) for label in (before_label, after_label) for b in BACKENDS for s in DEV}
        and set(long) == {(label, b, s) for label in (before_label, after_label) for b in BACKENDS for s in LONG}
        and set(sites) == {(b, m, s) for b in BACKENDS for m in METRICS for s in registered(m)},
        "B5 station grid",
    )
    values = {}
    for backend in BACKENDS:
        sides = []
        for side, label in (("before", before_label), ("after", after_label)):
            metrics = {}
            for m in METRICS:
                found = {}
                for site in registered(m):
                    row = sites[backend, m, site]
                    value = number(row[side])
                    source = dev[label, backend, site] if m in batch_compare.DEV_METRICS else long[label, backend, site]
                    field = m + "_error" if m in ("AGB", "BGB") else m
                    original = number(source[field])
                    if m in ("AGB", "BGB") and original is not None:
                        original = abs(original)
                    verify(
                        original == value
                        and (value is not None) == (source["status"] == "ok")
                        and int(row[side + "_seed_count"]) == int(value is not None),
                        "B5 station score mismatch",
                    )
                    if value is not None:
                        found[site] = value
                metrics[m] = found
            sides.append(metrics)
        values[backend] = tuple(sides)
    return values


def average_metrics(seed_values):
    """Each side needs two seeds at a site; the paired comparison takes their intersection."""
    values, counts = [], []
    verify(set(seed_values) == set(SEEDS), "two registered seeds")
    for i in (0, 1):
        metrics, availability = {}, {}
        for m in METRICS:
            support = {s: [seed_values[k][i][m][s] for k in SEEDS if s in seed_values[k][i][m]] for s in registered(m)}
            metrics[m] = {s: fmean(xs) for s, xs in support.items() if len(xs) == len(SEEDS)}
            availability[m] = {s: len(xs) for s, xs in support.items()}
        values.append(metrics)
        counts.append(availability)
    return values, counts


def pair_rows(header, before, after, counts):
    pairs, stations, results = [], [], {}
    for m in METRICS:
        result = results[m] = window_analysis.paired(before[m], after[m])
        base = dict(**header, metric=m, unit=batch_compare.UNITS[m])
        pairs.append(dict(**base, **seed_compare.pair_fields(result, len(registered(m)), len(registered(m)))))
        stations.extend(
            seed_compare.site_rows(base, before[m], after[m], result, registered(m), counts[0][m], counts[1][m])
        )
    return pairs, stations, results


def choice_index(tables, label, backend):
    rows = {}
    for r in tables["choices"]:
        if (r["objective"], r["backend"]) != (label, backend):
            continue
        key = (r["site"], r["target"])
        verify(key not in rows, "duplicate B5 decision")
        item = dict(target=r["target"], physical=r["physical"], own=r["own"], shared=r["shared"])
        for method in ("own", "shared"):
            verify(item[method] in (*assess.dev.ARMS, "tie"), "invalid B5 selection")
            for period in ("fit", "future"):
                field = f"{method}_{period}_delta"
                item[field] = number(r[field])
                verify((item[field] is None) == (item[method] == "tie"), "B5 missing physical consequence")
        rows[key] = item
    states = {
        r["site"]: r["status"] for r in tables["development"] if (r["objective"], r["backend"]) == (label, backend)
    }
    verify(
        set(states) == set(DEV)
        and set(rows) == {(s, t) for s, status in states.items() if status == "ok" for t in assess.dev.ARMS},
        "B5 choice or failure grid",
    )
    return rows, states


def choice_rows(tables, header, before_label, after_label):
    backend = header["backend"]
    before, before_status = choice_index(tables, before_label, backend)
    after, after_status = choice_index(tables, after_label, backend)
    cases = []
    fields = (
        "physical",
        "own",
        "shared",
        "own_fit_delta",
        "own_future_delta",
        "shared_fit_delta",
        "shared_future_delta",
    )
    for site in DEV:
        for target in assess.dev.ARMS:
            key = site, target
            cases.append(
                dict(
                    **header,
                    site=site,
                    target=target,
                    before_status=before_status[site],
                    after_status=after_status[site],
                    **{
                        f"{side}_{k}": rows.get(key, {}).get(k)
                        for side, rows in (("before", before), ("after", after))
                        for k in fields
                    },
                )
            )
    groups = []
    saved = indexed([r for r in tables["decisions"] if r["backend"] == backend], ("band", "truth", "method"))
    for band, sites in batch_choices.groups(assess.DEVELOPMENT).items():
        for truth, targets in (("base", ("base",)), ("changed", assess.dev.ARMS[1:])):
            for method in ("own", "shared"):
                counts = batch_choices.group_counts(before, after, sites, targets, method)
                item = saved.pop((band, truth, method))
                verify(all(int(item[k]) == v for k, v in counts.items()), "changed sealed choice counts")
                common = [(s, t) for s in sites for t in targets if (s, t) in before and (s, t) in after]
                unique = [k for k in common if "tie" not in (before[k][method], after[k][method])]
                costs = {}
                for phase in ("fit", "future"):
                    field = f"{method}_{phase}_delta"
                    for side, data in (("before", before), ("after", after)):
                        costs[f"{side}_{phase}_mean"] = fmean(data[k][field] for k in unique) if unique else None
                    costs[f"{phase}_mean_change"] = (
                        fmean(after[k][field] - before[k][field] for k in unique) if unique else None
                    )
                groups.append(dict(**header, band=band, truth=truth, method=method, **counts, **costs))
    verify(not saved, "orphan B5 choice counts")
    return cases, groups


def gate(header, results, decisions):
    dev, time = batch_compare.decisions(results)
    endpoints = all(results[m]["n"] == len(MAIN) and results[m]["delta"]["mean"] <= 0 for m in ("AGB", "BGB"))
    base = next(r for r in decisions if (r["band"], r["truth"], r["method"]) == ("all7", "base", "own"))
    base_move = base["common"] == len(assess.DEVELOPMENT) and base["after_wrong_move"] <= base["before_wrong_move"]
    return dict(
        **header,
        **batch_compare.decision_fields(dev, time),
        AGB_complete=results["AGB"]["n"] == len(MAIN),
        BGB_complete=results["BGB"]["n"] == len(MAIN),
        AGB_mae_nonincrease=results["AGB"]["n"] == len(MAIN) and results["AGB"]["delta"]["mean"] <= 0,
        BGB_mae_nonincrease=results["BGB"]["n"] == len(MAIN) and results["BGB"]["delta"]["mean"] <= 0,
        endpoints_eligible=endpoints,
        base_common=base["common"],
        base_before_wrong_move=base["before_wrong_move"],
        base_after_wrong_move=base["after_wrong_move"],
        base_move_eligible=base_move,
        full_eligible=dev["eligible"] and time["eligible"] and endpoints and base_move,
    )


def check_pairs(pairs, saved):
    """Recompute each sealed per-seed pair and retain the original metric values."""
    lookup = indexed(saved, ("backend", "metric"))
    for row in pairs:
        old = lookup.pop((row["backend"], row["metric"]))
        for key, value in row.items():
            if key in ("objective", "aggregation", "seed"):
                continue
            if isinstance(value, float):
                verify(isclose(value, float(old[key]), abs_tol=1e-12, rel_tol=1e-12), f"B5 pair {key}")
            else:
                verify(("" if value is None else str(value)) == old[key], f"B5 pair {key}")
    verify(not lookup, "orphan B5 pair")


def check_attempts(tables, labels):
    attempts = indexed(tables["attempts"], ("objective", "backend", "domain", "site", "arm"))
    expected = {(o, b, "development", s, a) for o in labels for b in BACKENDS for s in DEV for a in assess.dev.ARMS} | {
        (o, b, "long", s, "base") for o in labels for b in BACKENDS for s in LONG
    }
    verify(set(attempts) == expected, "B5 attempted trajectory grid")
    for key, item in attempts.items():
        _, _, domain, site, _ = key
        if site in (assess.DEV_FAILURE, assess.long.OLD_FAILURE):
            verify(item["status"] == "physical_failed", "missing original physical failure")
        elif item["status"] == "ok":
            verify(int(item["last_clock"]) == (140160 if domain == "development" else 876000), "B5 trajectory clock")
        else:
            verify(item["status"] == "failed" and item["reason"], "unresolved B5 trajectory")


def add_case(rows, tables, objective, seed, *, after_label=None):
    """Keep all reported roles, the admitted choice grid, and each seed's independent gates."""
    after_label = after_label or objective
    values = paired_metrics(tables, "historical", after_label)
    check_attempts(tables, ("historical", after_label))
    for name in ("overview", "development", "endpoints", "attempts", "terms", "work"):
        for r in tables[name]:
            # The source label is preserved as a side even for work's differently named role column.
            role = r.get("objective", r.get("role"))
            verify(role in ("historical", after_label), f"unknown B5 table side {name}")
            rows[name].append(
                dict(comparison=objective, repeat_seed=seed, side="before" if role == "historical" else "after", **r)
            )
    for backend, (before, after) in values.items():
        header = dict(objective=objective, aggregation="seed", seed=seed, backend=backend)
        counts = [{m: dict.fromkeys(side[m], 1) for m in METRICS} for side in (before, after)]
        pairs, stations, results = pair_rows(header, before, after, counts)
        check_pairs(pairs, [r for r in tables["pairs"] if r["backend"] == backend])
        rows["pairs"].extend(pairs)
        rows["sites"].extend(stations)
        cases, decisions = choice_rows(tables, header, "historical", after_label)
        rows["choices"].extend(cases)
        rows["decisions"].extend(decisions)
        rows["gates"].append(gate(header, results, decisions))
    return values


def interaction_rows(values):
    """Four-condition interaction on stations with all predictions; retain per-seed and two-seed denominators."""
    rows = []
    for backend in BACKENDS:
        for m in METRICS:
            by_seed = {}
            for seed in SEEDS:
                cases = [values[obj][seed][backend] for obj in OBJECTIVES]
                base = cases[0][0][m]
                verify(
                    all(left[m] == base for left, _ in cases), "different historical comparator across B5 objectives"
                )
                w, q, both = [right[m] for _, right in cases]
                by_seed[seed] = {
                    s: both[s] - w[s] - q[s] + base[s]
                    for s in registered(m)
                    if s in base and s in w and s in q and s in both
                }
                rows.extend(
                    dict(
                        aggregation="seed",
                        seed=seed,
                        backend=backend,
                        metric=m,
                        site=s,
                        n=int(s in by_seed[seed]),
                        interaction=by_seed[seed].get(s),
                    )
                    for s in registered(m)
                )
            for site in registered(m):
                matched = [by_seed[s][site] for s in SEEDS if site in by_seed[s]]
                rows.append(
                    dict(
                        aggregation="two_seed_site_mean",
                        seed=None,
                        backend=backend,
                        metric=m,
                        site=site,
                        n=len(matched),
                        interaction=fmean(matched) if len(matched) == len(SEEDS) else None,
                    )
                )
    return rows


def interaction_means(rows):
    groups = defaultdict(dict)
    for r in rows:
        key = tuple(r[k] for k in ("aggregation", "seed", "backend", "metric"))
        values = groups[key]
        if r["interaction"] is not None:
            values[r["site"]] = r["interaction"]
    return [
        dict(aggregation=a, seed=s, backend=b, metric=m, expected=len(registered(m)), **window_analysis.stats(values))
        for (a, s, b, m), values in groups.items()
    ]


def aggregate(base, objectives):
    rows, evidence, values = defaultdict(list), {}, {}
    for objective in objectives:
        values[objective] = {}
        for seed in SEEDS:
            tables, proof = load_summary(base, objective, seed)
            evidence[f"{objective}/{seed}"] = proof
            values[objective][seed] = add_case(rows, tables, objective, seed)
        for backend in BACKENDS:
            header = dict(objective=objective, aggregation="two_seed_site_mean", seed=None, backend=backend)
            sides, counts = average_metrics({s: values[objective][s][backend] for s in SEEDS})
            pairs, sites, _ = pair_rows(header, *sides, counts)
            rows["pairs"].extend(pairs)
            rows["sites"].extend(sites)
        gates = [r for r in rows["gates"] if r["objective"] == objective]
        strict, signed = [all(r["full_eligible"] for r in gates if r["backend"] == backend) for backend in BACKENDS]
        rows["eligibility"].append(
            dict(
                objective=objective,
                strict_both_seeds=strict,
                signed_both_seeds=signed,
                candidate_eligible=strict and signed,
            )
        )
    if set(objectives) == set(OBJECTIVES):
        rows["interaction"] = interaction_rows(values)
        rows["interaction_means"] = interaction_means(rows["interaction"])
    return rows, evidence


def run(args):
    wall, cpu = perf_counter(), process_time()
    import psutil

    verify(args.base.resolve() == (assess.ROOT / assess.BRIDGE).resolve(), "fixed B5 output root")
    verify(not args.output.exists(), "new B5 aggregation directory")
    proc = psutil.Process()
    verify(proc.cpu_affinity() == [args.cpu], "single CPU")
    worktree = worktree_identity()
    verify(sha(PLAN) == PLAN_SHA, "registered B5 training protocol")
    source = scripts(
        (
            "bridge_fit_summary",
            "bridge_assess_summary",
            "batch_compare",
            "batch_choices",
            "window_analysis",
            "seed_compare",
        )
    )
    objectives = OBJECTIVES if args.objective == "all" else (args.objective,)
    rows, evidence = aggregate(args.base, objectives)
    verify(
        all(
            sha(args.base / v["path"] / "run.json") == v["report"]
            and sha(args.base / v["path"] / "complete.json") == v["receipt"]
            for v in evidence.values()
        ),
        "changed B5 summary during aggregation",
    )
    verify(sha(PLAN) == PLAN_SHA and source == scripts(tuple(source)), "changed B5 aggregator")
    args.output.mkdir(parents=True, exist_ok=False)
    hashes = {}
    for name, data in rows.items():
        if not data:
            continue
        dest = args.output / f"BRIDGE_FIT_{name.upper()}.tsv"
        with dest.open("x", encoding="utf8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(data[0]), delimiter="\t", lineterminator="\n")
            writer.writeheader()
            writer.writerows(data)
        hashes[dest.name] = sha(dest)
    record = dict(
        objectives=objectives,
        seeds=SEEDS,
        source=source,
        protocol=PLAN_SHA,
        worktree=worktree,
        cpu=args.cpu,
        input_base=str(args.base.resolve()),
        inputs=evidence,
        counts={k: len(v) for k, v in rows.items()},
        cpu_s=process_time() - cpu,
        wall_s=perf_counter() - wall,
        peak_mib=proc.memory_info().peak_wset / 2**20,
    )
    write(args.output / "run.json", record)
    write(args.output / "complete.json", dict(run=sha(args.output / "run.json"), tables=hashes))
    return record


if __name__ == "__main__":
    run(cli)
