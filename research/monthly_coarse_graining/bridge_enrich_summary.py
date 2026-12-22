"""B23 原开发与长期站对 B10 joint 和 historical 的两种子评价。"""

import argparse
import os
from pathlib import Path
from time import perf_counter, process_time


def options(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "cache", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--cpu", type=int, required=True)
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

import numpy as np

from . import bridge_annual as annual
from . import bridge_enrich_assess as assess
from . import bridge_enrich_readback as read
from . import bridge_pair_assess_summary as joint_read
from . import bridge_pair_summary as comparison
from . import seed_summary
from .compact_audit import read_json, sha
from .confirm_inputs import worktree_identity
from .delivery_capture import verify
from .fit_horizon import write
from .fit_water import identity, scripts
from .memory_inputs import runtime

SEEDS, BACKENDS = assess.SEEDS, comparison.BACKENDS
OBJECTIVE = assess.OBJECTIVE
REFERENCES = ("historical", "joint")
MODELS = (*REFERENCES, OBJECTIVE)


def source_ids():
    return read.source_ids() | comparison.source_ids() | scripts(("bridge_annual", "bridge_enrich_summary"))


def summary_path(root):
    return root / assess.ASSESS / "summary"


def joint_summary(root, seed, ident):
    folder = root / assess.pair.BASE / "assess" / "joint" / str(seed) / "summary"
    return joint_read.load_summary(root, folder, "joint", seed, ident)


def check_pairing(evidence, seed):
    prior, joint, enrich = (evidence[f"{label}/{seed}"] for label in MODELS)
    verify(
        all(joint["starting"][k] == v for k, v in prior["fit"].items())
        and joint["starting"]["step"] == 1450
        and joint["starting"] == enrich["starting"]
        and joint["fit"] == enrich["joint_fit"]
        and enrich["rotation"]["joint"] == joint["fit"]["report"]
        and enrich["fit"]["network"] == joint["fit"]["network"] == prior["fit"]["network"],
        "B23 same-seed initial weights, ordinary architecture and B10 reference",
    )


def long_gate(pairs, reference, seed, backend):
    """Use the original eight, annual future24 errors and the registered support count."""
    relevant = {
        (r["variable"], r["metric"]): r
        for r in pairs
        if (r["reference"], r["seed"], r["backend"], r["window"]) == (reference, seed, backend, "future24")
    }
    measures = {
        "AGB_mae": ("AGB", "mae", True, 5),
        "BGB_mae": ("BGB", "mae", True, 5),
        "AGB_end": ("AGB", "end_error", False, 0),
        "BGB_end": ("BGB", "end_error", False, 0),
        "GPP_mae": ("GPP", "mae", False, 0),
        "NPP_mae": ("NPP", "mae", False, 0),
    }
    result = {}
    for name, (variable, metric, decrease, sites) in measures.items():
        row = relevant[variable, metric]
        complete = row["before_n"] == row["after_n"] == row["n"] == len(annual.MAIN)
        change = row["magnitude_change"]
        result.update(
            {
                f"{name}_n": row["n"],
                f"{name}_improved": row["improved"],
                f"{name}_change": change,
                f"{name}_eligible": complete and (change < 0 if decrease else change <= 0) and row["improved"] >= sites,
            }
        )
    result["long_eligible"] = all(result[f"{name}_eligible"] for name in measures)
    return result


def development_gate(before, after, decisions):
    """Seven complete paired development sites, with original own-residual choices."""
    result = {}
    expected = set(assess.pair.original.DEVELOPMENT)
    for metric in ("A", "B", "D"):
        a, b = before[metric], after[metric]
        common = a.keys() & b.keys()
        complete = set(a) == set(b) == expected
        change = fmean(b[site] - a[site] for site in common) if common else None
        improved = sum(b[site] < a[site] for site in common)
        eligible = complete and (change < 0 and improved >= 4 if metric == "D" else change <= 0)
        result.update(
            {
                f"{metric}_n": len(common),
                f"{metric}_change": change,
                f"{metric}_improved": improved,
                f"{metric}_eligible": eligible,
            }
        )
    counts = {r["truth"]: r for r in decisions if (r["band"], r["method"]) == ("all7", "own")}
    verify(set(counts) == {"base", "changed"}, "B23 complete choice groups")
    base, changed = counts["base"], counts["changed"]
    move = base["common"] == len(expected) and base["after_wrong_move"] <= base["before_wrong_move"]
    hit = changed["common"] == 2 * len(expected) and changed["after_correct"] >= changed["before_correct"]
    result.update(
        base_common=base["common"],
        base_before_wrong_move=base["before_wrong_move"],
        base_after_wrong_move=base["after_wrong_move"],
        base_move_eligible=move,
        changed_common=changed["common"],
        changed_before_correct=changed["before_correct"],
        changed_after_correct=changed["after_correct"],
        changed_hit_eligible=hit,
        development_eligible=move and hit and all(result[f"{m}_eligible"] for m in ("A", "B", "D")),
    )
    return result


def eligibility(gates):
    expected = {(OBJECTIVE, ref, seed, backend) for ref in REFERENCES for seed in SEEDS for backend in BACKENDS}
    verify(
        len(gates) == len(expected)
        and {(r["objective"], r["reference"], r["seed"], r["backend"]) for r in gates} == expected,
        "B23 comparison gate grid",
    )
    rows = []
    for ref in REFERENCES:
        data = [r for r in gates if r["reference"] == ref]
        row = dict(objective=OBJECTIVE, reference=ref)
        for domain in ("long", "development"):
            for backend in BACKENDS:
                row[f"{domain}_{backend}_both_seeds"] = all(
                    r[f"{domain}_eligible"] for r in data if r["backend"] == backend
                )
            row[f"{domain}_eligible"] = all(row[f"{domain}_{backend}_both_seeds"] for backend in BACKENDS)
        row["full_eligible"] = row["long_eligible"] and row["development_eligible"]
        rows.append(row)
    by_ref = {r["reference"]: r for r in rows}
    joint = by_ref["joint"]
    return rows, dict(
        objective=OBJECTIVE,
        vs_historical=by_ref["historical"]["full_eligible"],
        vs_joint=joint["full_eligible"],
        long_eligible=joint["long_eligible"],
        development_eligible=joint["development_eligible"],
        forecast_eligible=joint["full_eligible"],
    )


def long_path(root, model, seed):
    if model == "historical":
        return assess.pair.original.historical_path(root, "long", seed)
    if model == "joint":
        return root / assess.pair.BASE / "assess" / "joint" / str(seed) / "long"
    verify(model == OBJECTIVE, "B23 annual model")
    return assess.forecast_path(root, seed, "long")


def annual_arrays(rows):
    """Reconstruct the six annual end stocks/totals from independently checked scores."""
    ordered = sorted(rows, key=lambda r: int(r["year"]))
    verify(tuple(int(r["year"]) for r in ordered) == annual.YEARS, "B23 annual clock")
    arrays = tuple(
        np.array([[float(r[f"{v}_{kind}"]) for v in annual.OBS] for r in ordered], dtype=np.float64)
        for kind in ("physical", "predicted")
    )
    verify(all(np.isfinite(a).all() for a in arrays), "B23 finite annual results")
    return arrays


def annual_results(root, tables, evidence):
    """Use validated annual reductions and bind each score to its sealed forecast report."""
    results, canonical, sources, receipts = {}, {}, {}, {}
    manifests = None
    for (model, seed), tableset in tables.items():
        folder = long_path(root, model, seed)
        record, digest = assess.pair.weak_directions.complete_report(folder)
        proof = {Path(p).resolve(): h for p, h in evidence[f"{model}/{seed}"]["proof"].items()}
        verify(
            proof[folder.resolve()] == digest
            and record["fit"] == evidence[f"{model}/{seed}"]["fit"]
            and record["seed"] == seed
            and record["kind"] == "long"
            and tuple(record["sites"]) == assess.pair.long.SITES,
            "B23 annual forecast identity",
        )
        receipts[str(folder.resolve())] = dict(report=digest, receipt=sha(folder / "complete.json"))
        if manifests is None:
            manifests = record["physical"]
        verify(record["physical"] == manifests, "B23 unchanged frozen physical manifest")
        groups = defaultdict(list)
        for row in tableset["annual"]:
            if row["site"] in annual.MAIN:
                verify(row["role"] == "main" and row["backend"] in BACKENDS, "B23 annual station role")
                groups[row["backend"], row["site"]].append(row)
        for site in annual.MAIN:
            entry = record["sites"][site]
            verify(entry["role"] == "main" and entry["status"] in ("ok", "model_failed"), "B23 main station status")
            origin = (entry["physical"], entry["parameters"])
            if site in sources:
                verify(sources[site][0] == origin, "B23 same-site source or parameters changed")
            else:
                sources[site] = (origin, folder / site, entry)
            for backend in BACKENDS:
                attempt = entry["backends"][backend]
                rows = groups.pop((backend, site), [])
                modeled, original_scores = None, None
                if attempt["status"] == "ok":
                    physical, modeled = annual_arrays(rows)
                    from_report = [
                        dict(
                            year=year,
                            **{
                                f"{name}_{kind}": score[kind][name]
                                for name in annual.OBS
                                for kind in ("physical", "predicted")
                            },
                        )
                        for year, score in zip(annual.YEARS, attempt["periods"]["annual"], strict=True)
                    ]
                    for a, b in zip((physical, modeled), annual_arrays(from_report), strict=True):
                        np.testing.assert_array_equal(a, b)
                    if site in canonical:
                        np.testing.assert_array_equal(canonical[site], physical)
                    else:
                        canonical[site] = physical
                    original_scores = {
                        window: {k: attempt["periods"][window][k] for k in ("T", "components", "stock_end_error")}
                        for window in annual.WINDOWS
                    }
                else:
                    verify(attempt["status"] == "failed" and not rows, "B23 scored failed forecast")
                results[model, seed, backend, site] = dict(
                    status=attempt["status"],
                    reason=attempt.get("reason"),
                    modeled=modeled,
                    original_scores=original_scores,
                    reference_sha=entry["reference"],
                    daily_sha=attempt.get("daily"),
                    final_sha=attempt.get("final"),
                    attempt_sha=attempt["attempt_receipt"],
                    report=digest,
                    checkpoint=record["fit"]["weights"],
                    parameters=entry["parameters"],
                    training_years=record["training_windows"][site],
                )
                verify(
                    results[model, seed, backend, site]["training_years"] == 24, "B23 original eight training window"
                )
        verify(not groups, "unbound B23 annual rows")
    for site, (_, folder, entry) in sources.items():
        if site not in canonical:
            ref, _ = annual.reference(folder, entry)
            canonical[site] = annual.annual_values(ref)
    for (_, _, _, site), item in results.items():
        item["physical"] = canonical[site]
    verify(
        set(results) == {(m, s, b, site) for m in MODELS for s in SEEDS for b in BACKENDS for site in annual.MAIN},
        "B23 full annual slot grid",
    )
    return results, receipts


def collect(root, ident):
    rows, tables, evidence, values = defaultdict(list), {}, {}, {}
    for seed in SEEDS:
        tables["historical", seed], evidence[f"historical/{seed}"] = comparison.historical(root, seed, ident)
        tables["joint", seed], evidence[f"joint/{seed}"] = joint_summary(root, seed, ident)
        tables[OBJECTIVE, seed], evidence[f"{OBJECTIVE}/{seed}"] = read.load_summary(root, seed, ident)
        check_pairing(evidence, seed)
        print("B23 paired", seed, flush=True)
    first, second = (evidence[f"{OBJECTIVE}/{s}"] for s in SEEDS)
    verify(
        first["training_windows"] == second["training_windows"]
        and all(
            first["rotation"][k] == second["rotation"][k]
            for k in ("selection", "teacher", "verification", "rotated_sites")
        ),
        "B23 same admitted high-CO2 cohort and windows across seeds",
    )
    for key, data in tables.items():
        values[key] = comparison.model_values(data, *key)
        for name, items in data.items():
            rows["raw_choices" if name == "choices" else name].extend(items)
    for reference in REFERENCES:
        comparison.add_comparison(rows, tables, values, OBJECTIVE, reference)
    rows["original_gates"] = rows.pop("gates")
    results, receipts = annual_results(root, tables, evidence)
    trajectories, intervals, scores, attempts = annual.site_tables(results)
    annual_pairs, annual_sites = annual.paired_statistics(intervals, tuple((OBJECTIVE, ref) for ref in REFERENCES))
    rows.update(
        annual_trajectories=trajectories,
        annual_periods=list(intervals.values()),
        annual_period_means=annual.station_means(intervals, MODELS),
        annual_pairs=annual_pairs,
        annual_pair_sites=annual_sites,
        annual_means=annual.annual_means(results, MODELS),
        annual_original_scores=scores,
        annual_attempts=attempts,
    )
    for reference in REFERENCES:
        for seed in SEEDS:
            for backend in BACKENDS:
                before, after = (values[m, seed][backend] for m in (reference, OBJECTIVE))
                choices = [
                    r
                    for r in rows["decisions"]
                    if (r["reference"], r["seed"], r["backend"]) == (reference, seed, backend)
                ]
                row = dict(objective=OBJECTIVE, reference=reference, seed=seed, backend=backend)
                row.update(
                    long_gate(annual_pairs, reference, seed, backend), **development_gate(before, after, choices)
                )
                row["full_eligible"] = row["long_eligible"] and row["development_eligible"]
                rows["gates"].append(row)
    rows["eligibility"], decision = eligibility(rows["gates"])
    rows["candidate"] = [decision]
    fits, contrasts = len(MODELS) * len(SEEDS), len(REFERENCES)
    verify(
        len(rows["attempts"]) == 68 * fits
        and len(rows["development"]) == 16 * fits
        and len(rows["endpoints"]) == 20 * fits
        and len(rows["work"]) == 3 * fits
        and len(rows["pairs"]) == 36 * contrasts
        and len(rows["sites"]) == 270 * contrasts
        and len(rows["choices"]) == 96 * contrasts
        and len(rows["decisions"]) == 64 * contrasts
        and len(rows["gates"]) == 4 * contrasts
        and len(trajectories) == fits * len(BACKENDS) * len(annual.MAIN) * len(annual.YEARS),
        "B23 complete raw and paired denominator",
    )
    return rows, evidence, receipts


def check_evidence(root, evidence):
    comparison.check_evidence(evidence)
    for seed in SEEDS:
        folders = dict(
            historical=assess.pair.original.historical_path(root, "fit", seed),
            joint=assess.joint_path(root, seed),
            enrich=assess.fit_path(root, seed),
        )
        for label, folder in folders.items():
            ck = evidence[f"{label}/{seed}"]["fit"]
            meta = read_json(folder / "run.json", ck["report"])
            verify(
                assess.pair.shared_assess.provenance(folder, ck["step"], meta["roster"]) == ck
                and assess.pair.spatial_evidence.digest(folder / meta["checkpoints"][str(ck["step"])]["file"])
                == ck["weights"],
                "changed B23 comparison checkpoint",
            )


def run(args):
    wall, cpu = perf_counter(), process_time()
    verify(args.root.resolve() == assess.ROOT.resolve(), "fixed B23 physical root")
    verify(
        args.output.resolve() == summary_path(args.root).resolve() and not args.output.exists(),
        "registered fresh B23 aggregate directory",
    )
    proc, ident = runtime(args)
    verify(proc.cpu_affinity() == [args.cpu] and all(os.getenv(k) == v for k, v in assess.ENV.items()), "single CPU")
    worktree = worktree_identity()
    source, protocol = source_ids(), assess.protocol_digest()
    rows, evidence, annual_receipts = collect(args.root, ident)
    check_evidence(args.root, evidence)
    for path, receipt in annual_receipts.items():
        verify(
            sha(Path(path) / "run.json") == receipt["report"]
            and sha(Path(path) / "complete.json") == receipt["receipt"],
            "changed B23 annual source report",
        )
    verify(source == source_ids() and protocol == assess.protocol_digest(), "changed B23 assessment sources")
    hashes = seed_summary.scale.export(
        args.output, {f"BRIDGE_ENRICH_ASSESS_{name.upper()}": values for name, values in rows.items() if values}
    )
    record = dict(
        **identity(args),
        worktree=worktree,
        runtime=ident,
        source=source,
        protocol=protocol,
        scoring_protocol=assess.pair.batch.protocol_digest(),
        comparisons=[(OBJECTIVE, ref) for ref in REFERENCES],
        inputs=evidence,
        annual_receipts=annual_receipts,
        counts={k: len(v) for k, v in rows.items()},
        eligibility=rows["eligibility"],
        candidate=rows["candidate"][0],
        cpu_s=process_time() - cpu,
        wall_s=perf_counter() - wall,
        peak_mib=proc.memory_info().peak_wset / 2**20,
    )
    verify(record["peak_mib"] < 3072, "B23 summary memory limit")
    write(args.output / "run.json", record)
    write(args.output / "complete.json", dict(run=sha(args.output / "run.json"), **hashes))
    print(record["counts"], record["candidate"], record["cpu_s"], flush=True)
    return record


if __name__ == "__main__":
    run(cli)
