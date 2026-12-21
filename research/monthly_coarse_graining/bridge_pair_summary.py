"""B10 开发、长期及三配置选择：同时与旧主干和同批 grouped 配对。"""

import argparse
import os
from pathlib import Path
from time import perf_counter, process_time


def options(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "cache", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--cpu", type=int, required=True)
    parser.add_argument("--objectives", nargs="+", choices=("grouped", "base", "response", "joint"), default=None)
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

from collections import defaultdict
from statistics import fmean

from . import batch_assess, batch_choices, batch_compare, bridge_assess_summary, seed_summary, weak_directions
from . import bridge_fit_summary as paired
from . import bridge_pair_assess as assess
from . import bridge_pair_assess_summary as read
from .compact_audit import sha
from .confirm_inputs import worktree_identity
from .delivery_capture import verify
from .fit_horizon import write
from .fit_water import identity, scripts
from .memory_inputs import runtime

OBJECTIVES = assess.OBJECTIVES
SEEDS = assess.SEEDS
BACKENDS = paired.BACKENDS
METRICS = paired.METRICS


def comparison_grid(objectives):
    """Grouped is included whenever a new objective must be compared with its training control."""
    requested = tuple(objectives)
    verify(
        requested and len(set(requested)) == len(requested) and set(requested) <= set(OBJECTIVES),
        "B10 objective selection",
    )
    loaded = tuple(o for o in OBJECTIVES if o == "grouped" or o in requested)
    pairs = [(o, "historical") for o in loaded]
    pairs.extend((o, "grouped") for o in loaded if o != "grouped")
    return loaded, tuple(pairs)


def historical(root, seed, ident):
    """One original raw readback per seed, independently of the number of B10 candidates."""
    records, proof, successful = {}, {}, {}
    paths = {k: assess.original.historical_path(root, k, seed) for k in assess.KINDS}
    expected = assess.original.CONTROL[seed]
    for k, path in paths.items():
        r, digest, n = batch_assess.readback(root, path, ident)
        verify(
            digest == expected[k]
            and r["fit"]["report"] == expected["fit"]
            and r["fit"]["weights"] == expected["weights"],
            "changed original M48 forecast",
        )
        records[k], successful[k], proof[str(path)] = r, n, digest
    fit = assess.original.historical_path(root, "fit", seed)
    meta, digest = weak_directions.complete_report(fit)
    verify(digest == expected["fit"], "changed original M48 fit")
    records["fit"], proof[str(fit)] = meta, digest
    rows, _ = bridge_assess_summary.extract(records, paths, ident, root, successful)
    tables = {k: [dict(objective="historical", **r) for r in v] for k, v in rows.items()}
    tables["work"] = []
    for stage in ("fit", *assess.KINDS):
        r = records[stage]
        path = fit if stage == "fit" else paths[stage]
        tables["work"].append(
            dict(
                objective="historical",
                seed=seed,
                stage=stage,
                report=proof[str(path)],
                cpu=r["cpu"],
                git=r["git"],
                cpu_s=r["cpu_s"],
                wall_s=r["wall_s"],
                peak_mib=r["peak_mib"],
            )
        )
    return tables, dict(proof=proof, successful=successful, fit=records["validation"]["fit"])


def model_values(tables, objective, seed):
    """Extract complete-site scores from one sealed model, retaining failures separately."""
    verify(
        all(
            r["objective"] == objective and int(r["seed"]) == seed
            for name in ("development", "endpoints", "attempts", "choices")
            for r in tables[name]
        ),
        "wrong B10 model",
    )
    development = paired.indexed(tables["development"], ("backend", "site"))
    endpoints = paired.indexed(tables["endpoints"], ("backend", "site"))
    verify(
        set(development) == {(b, s) for b in BACKENDS for s in paired.DEV}
        and set(endpoints) == {(b, s) for b in BACKENDS for s in paired.LONG},
        "B10 planned station slots",
    )
    paired.check_attempts(tables, (objective,))
    values = {}
    for backend in BACKENDS:
        metrics = {}
        for m in METRICS:
            found = {}
            for site in paired.registered(m):
                row = development[backend, site] if m in batch_compare.DEV_METRICS else endpoints[backend, site]
                raw = paired.number(row[m + "_error"] if m in ("AGB", "BGB") else row[m])
                verify((raw is not None) == (row["status"] == "ok"), "B10 scored failed station")
                if raw is not None:
                    value = abs(raw) if m in ("AGB", "BGB") else raw
                    verify(value >= 0, "negative B10 error")
                    found[site] = value
            metrics[m] = found
        verify(
            metrics["A"].keys() == metrics["B"].keys() == metrics["D"].keys()
            and metrics["T"].keys() == metrics["AGB"].keys() == metrics["BGB"].keys(),
            "B10 complete metric rows",
        )
        paired.choice_index(tables, objective, backend)
        values[backend] = metrics
    return values


def comparison_choices(before, after, header):
    """Use the established three-choice group counts, then the same physical fit/future reduction."""
    labels = (header["reference"], header["objective"])
    tables = {k: before[k] + after[k] for k in ("choices", "development")}
    left, _ = paired.choice_index(tables, labels[0], header["backend"])
    right, _ = paired.choice_index(tables, labels[1], header["backend"])
    tables["decisions"] = [
        dict(
            backend=header["backend"],
            band=band,
            truth=truth,
            method=method,
            **batch_choices.group_counts(left, right, sites, targets, method),
        )
        for band, sites in batch_choices.groups(assess.original.DEVELOPMENT).items()
        for truth, targets in (("base", ("base",)), ("changed", assess.dev.ARMS[1:]))
        for method in ("own", "shared")
    ]
    return paired.choice_rows(tables, header, *labels)


def add_comparison(rows, tables, values, objective, reference):
    """Construct per-seed gates plus two-seed station means for one registered contrast."""
    for seed in SEEDS:
        before, after = tables[reference, seed], tables[objective, seed]
        for backend in BACKENDS:
            a, b = values[reference, seed][backend], values[objective, seed][backend]
            header = dict(objective=objective, reference=reference, aggregation="seed", seed=seed, backend=backend)
            counts = [{m: dict.fromkeys(side[m], 1) for m in METRICS} for side in (a, b)]
            pairs, sites, results = paired.pair_rows(header, a, b, counts)
            cases, decisions = comparison_choices(before, after, header)
            rows["pairs"].extend(pairs)
            rows["sites"].extend(sites)
            rows["choices"].extend(cases)
            rows["decisions"].extend(decisions)
            rows["gates"].append(paired.gate(header, results, decisions))
    for backend in BACKENDS:
        header = dict(
            objective=objective, reference=reference, aggregation="two_seed_site_mean", seed=None, backend=backend
        )
        means, counts = paired.average_metrics(
            {s: (values[reference, s][backend], values[objective, s][backend]) for s in SEEDS}
        )
        pairs, sites, _ = paired.pair_rows(header, *means, counts)
        rows["pairs"].extend(pairs)
        rows["sites"].extend(sites)


def eligibility(gates, comparisons):
    rows = []
    for objective, reference in comparisons:
        data = [r for r in gates if (r["objective"], r["reference"]) == (objective, reference)]
        verify(
            {(r["seed"], r["backend"]) for r in data} == {(s, b) for s in SEEDS for b in BACKENDS} and len(data) == 4,
            "B10 gate grid",
        )
        strict, signed = [all(r["full_eligible"] for r in data if r["backend"] == backend) for backend in BACKENDS]
        rows.append(
            dict(
                objective=objective,
                reference=reference,
                primary=objective == "joint",
                strict_both_seeds=strict,
                signed_both_seeds=signed,
                full_eligible=strict and signed,
            )
        )
    selected = {r["reference"]: r["full_eligible"] for r in rows if r["objective"] == "joint"}
    if not selected:
        return rows, []
    verify(set(selected) == {"historical", "grouped"}, "both B10 primary references")
    return rows, [
        dict(
            objective="joint",
            vs_historical=selected["historical"],
            vs_grouped=selected["grouped"],
            primary_eligible=all(selected.values()),
        )
    ]


def interaction_rows(values):
    """2×2 interaction on complete four-condition station records, separately for each seed."""
    rows = []
    for backend in BACKENDS:
        for m in METRICS:
            by_seed = {}
            for seed in SEEDS:
                g, b, d, j = (values[o, seed][backend][m] for o in OBJECTIVES)
                found = by_seed[seed] = {
                    s: j[s] - b[s] - d[s] + g[s]
                    for s in paired.registered(m)
                    if s in g and s in b and s in d and s in j
                }
                rows.extend(
                    dict(
                        aggregation="seed",
                        seed=seed,
                        backend=backend,
                        metric=m,
                        site=s,
                        n=int(s in found),
                        interaction=found.get(s),
                    )
                    for s in paired.registered(m)
                )
            for site in paired.registered(m):
                complete = [v[site] for v in by_seed.values() if site in v]
                rows.append(
                    dict(
                        aggregation="two_seed_site_mean",
                        seed=None,
                        backend=backend,
                        metric=m,
                        site=site,
                        n=len(complete),
                        interaction=fmean(complete) if len(complete) == len(SEEDS) else None,
                    )
                )
    return rows


def collect(root, ident, requested):
    loaded, comparisons = comparison_grid(requested)
    tables, evidence, values, rows = {}, {}, {}, defaultdict(list)
    for seed in SEEDS:
        tables["historical", seed], evidence[f"historical/{seed}"] = historical(root, seed, ident)
        for objective in loaded:
            folder = root / assess.BASE / "assess" / objective / str(seed) / "summary"
            tables[objective, seed], evidence[f"{objective}/{seed}"] = read.load_summary(
                root, folder, objective, seed, ident
            )
        print("read B10", seed, flush=True)
    for key, data in tables.items():
        values[key] = model_values(data, *key)
        for name, records in data.items():
            dest = "raw_choices" if name == "choices" else name
            rows[dest].extend(records)
    for objective, reference in comparisons:
        add_comparison(rows, tables, values, objective, reference)
    rows["eligibility"], primary = eligibility(rows["gates"], comparisons)
    if primary:
        rows["primary"] = primary
    if set(loaded) == set(OBJECTIVES):
        rows["interaction"] = interaction_rows(values)
        rows["interaction_means"] = paired.interaction_means(rows["interaction"])
    cases, models = len(comparisons), 2 * (len(loaded) + 1)
    verify(
        len(rows["attempts"]) == 68 * models
        and len(rows["development"]) == 16 * models
        and len(rows["endpoints"]) == 20 * models
        and len(rows["pairs"]) == 36 * cases
        and len(rows["sites"]) == 270 * cases
        and len(rows["choices"]) == 96 * cases
        and len(rows["decisions"]) == 64 * cases
        and len(rows["gates"]) == 4 * cases,
        "B10 aggregate grid",
    )
    return rows, evidence, loaded, comparisons


def source_ids():
    return read.source_ids() | scripts(("bridge_assess_summary", "bridge_pair_summary"))


def check_evidence(evidence):
    for item in evidence.values():
        verify(
            all(sha(Path(path) / "run.json") == digest for path, digest in item["proof"].items()),
            "changed B10 source report",
        )
        if "path" in item:
            path = Path(item["path"])
            verify(
                sha(path / "run.json") == item["report"] and sha(path / "complete.json") == item["receipt"],
                "changed B10 per-fit summary",
            )
            verify(
                all(h is None or sha(path / (k + ".tsv")) == h for k, h in item["tables"].items()),
                "changed B10 score table",
            )


def run(args):
    wall, cpu = perf_counter(), process_time()
    verify(args.root.resolve() == assess.ROOT.resolve(), "fixed B10 physical root")
    verify(
        args.output.resolve().is_relative_to((args.root / assess.BASE).resolve()) and not args.output.exists(),
        "new B10 aggregate directory",
    )
    proc, ident = runtime(args)
    verify(
        proc.cpu_affinity() == [args.cpu] and all(os.getenv(k) == v for k, v in assess.ENV.items()),
        "CPU/thread contract",
    )
    worktree = worktree_identity()
    source, protocol = source_ids(), assess.protocol_digest()
    requested = OBJECTIVES if args.objectives is None else tuple(args.objectives)
    rows, evidence, loaded, comparisons = collect(args.root, ident, requested)
    check_evidence(evidence)
    verify(source == source_ids() and protocol == assess.protocol_digest(), "changed B10 evaluator or protocol")
    hashes = seed_summary.scale.export(
        args.output, {f"BRIDGE_PAIR_ASSESS_{k.upper()}": v for k, v in rows.items() if v}
    )
    result = dict(
        **identity(args),
        worktree=worktree,
        runtime=ident,
        source=source,
        protocol=protocol,
        requested=requested,
        objectives=loaded,
        comparisons=comparisons,
        inputs=evidence,
        counts={k: len(v) for k, v in rows.items()},
        primary=rows.get("primary", []),
        cpu_s=process_time() - cpu,
        wall_s=perf_counter() - wall,
        peak_mib=proc.memory_info().peak_wset / 2**20,
    )
    verify(result["peak_mib"] < 3072, "B10 aggregate memory limit")
    write(args.output / "run.json", result)
    write(args.output / "complete.json", dict(run=sha(args.output / "run.json"), **hashes))
    print(result["counts"], result["primary"], result["cpu_s"], flush=True)
    return result


if __name__ == "__main__":
    run(cli)
