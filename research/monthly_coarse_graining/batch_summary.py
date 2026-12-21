"""Join the frozen A2 and A5 comparisons from verified predictions, without re-fitting."""

import argparse
import csv
from collections import defaultdict
from math import fsum, isclose
from pathlib import Path
from time import perf_counter, process_time

from . import batch_choices as decision
from . import batch_compare as compare
from . import batch_evidence as evidence
from . import batch_features as extract
from . import batch_review as review
from . import seed_summary as repeat
from . import window_long
from .compact_audit import sha
from .delivery_capture import verify
from .fit_horizon import write
from .fit_water import identity, scripts
from .memory_inputs import runtime

SOURCES = tuple(
    dict.fromkeys(
        review.SOURCES + ("batch_choices", "batch_evidence", "batch_features", "batch_compare", "batch_summary")
    )
)
BACKENDS = repeat.analysis.BACKENDS
SUMMARY = "network_comparison_2add5858/summary"
PUBLISHED = {
    "seed": "9e6e7c7657ff01e64234b60cbd8411712f4738efec78729084b5220cc8d39408",
    "first": "5eeca6b2c183844f0e56a60af4e8e10601f74486b146a4e856600f15d6d18125",
}


def benchmarks(root):
    paths = {
        "seed": root / repeat.fit.BASE / "summary/overview.tsv",
        "first": root / review.window_fit.BASE / SUMMARY / "overview.tsv",
    }
    lookup = {}
    for kind, p in paths.items():
        verify(sha(p) == PUBLISHED[kind], "different historical scores")
        with p.open(encoding="utf8") as fp:
            for row in csv.DictReader(fp, delimiter="\t"):
                if kind == "seed":
                    key = row["family"], row["task"], int(row["seed"]), "short", row["backend"]
                elif row["trial"] == "expanded_extended":
                    key = row["family"], "expanded", 17, "extended", row["backend"]
                else:
                    continue
                lookup[key] = row
    verify(
        set(lookup) == {(*k, b) for k in review.GRID if review.historical(k) for b in BACKENDS}, "incomplete benchmark"
    )
    return lookup


PUBLISHED_FIELDS = (
    "development_n long_n A B D selection T D_worst D_site T_worst T_site eligible_signs right_signs "
    "training_balance forecast_balance AGB_mae BGB_mae correct_at_base moved_at_base base_ties changed_n "
    "chosen_true chosen_ties changed_stay other_move future_better future_worse future_same shared_true "
    "shared_ties both_correct only_own only_shared both_wrong either_tied"
).split()


def match_published(row, old):
    """The published controls retain the same missing values, decisions and denominators."""
    fields = PUBLISHED_FIELDS + (["AGB_bias", "BGB_bias"] if "trial" in old else [])
    for k in fields:
        if old[k] == "":
            verify(row[k] is None, "missing field filled: " + k)
        elif k in ("D_site", "T_site"):
            verify(row[k] == old[k], "changed worst site: " + k)
        else:
            verify(
                row[k] is not None and isclose(row[k], float(old[k]), rel_tol=1e-12, abs_tol=1e-12),
                "historical metric changed: " + k,
            )


def tag(key):
    family, task, seed, mode = key
    return dict(family=family, task=task, seed=seed, mode=mode)


def checks(root, proof):
    rows = []
    audit, seal = review.parents.verify_audit(root / review.fit.BASE / "parents")
    proof[str(root / review.fit.BASE / "parents")] = seal
    for family in compare.FAMILIES:
        for mode in ("more", "extended"):
            digest = review.fit.control_proof(root, family, mode)
            folder = review.fit.control_path(root, family, mode)
            r, actual = review.weak_directions.complete_report(folder)
            verify(digest == actual, "control changed")
            proof[str(folder)] = digest
            rows.append(
                dict(
                    family=family,
                    mode=mode,
                    seed=17,
                    start=r["offset"],
                    end=r["completed"],
                    values=sum(v["replay"]["count"] for v in r["history"]),
                    max_diagnostic=max(v["replay"]["max_abs"] for v in r["history"]),
                    state_values=r["comparison"]["count"],
                    max_state=r["comparison"]["max_abs"],
                    report=digest,
                    cpu_s=r["cpu_s"],
                    wall_s=r["wall_s"],
                )
            )
    return rows, audit


def accounting(key, meta, records, receipt, digest, bill, timings, archives):
    proof = receipt["receipts"]
    return dict(
        **tag(key),
        historical=review.historical(key),
        parameters=meta["parameters"],
        pre=meta["starting"]["report"],
        training_report=proof["fit"],
        weights=receipt["checkpoint"]["weights"],
        fit_git=meta["git"],
        cpu=meta["cpu"],
        start=meta.get("offset", 0),
        end=meta["completed"],
        updates=bill["steps"],
        examples=bill["examples"],
        years=bill["years"],
        clipped=sum(g["clipped"] for g in bill["by_batch"].values()),
        **timings,
        **archives,
        **{part + "_cpu_s": v for part, v in bill["parts_s"]["cpu_s"].items()},
        **{
            f"{kind}_{field}": records[kind][field]
            for kind in review.KINDS
            for field in ("cpu_s", "wall_s", "peak_mib", "cpu", "git")
        },
        validation_report=proof["validation"],
        long_report=proof["long"],
        review_report=digest,
        review_cpu_s=receipt["cpu_s"],
        review_wall_s=receipt["wall_s"],
        review_peak_mib=receipt["peak_mib"],
    )


def add_variant(rows, key, records, bill, references, targets, paths, successful, models, old):
    dev, long = records["validation"], records["long"]
    name = review.suffix(key).as_posix().replace("/", "_")
    result = repeat.selections(paths["validation"], name, dev, targets)
    for label, items in result.items():
        rows[label].extend({**tag(key), **item} for item in items)
    attempts = []
    for backend in BACKENDS:
        prefix = dict(**tag(key), backend=backend)
        info = repeat.scale.stations(dev, long, backend)
        stock, mae = repeat.endpoints(long, info, backend, references)
        metrics = extract.metrics(info, stock)
        models[(*key, backend)] = metrics
        raw = extract.attempts(dev, long, backend)
        attempts.extend(raw)
        for table, values in (
            ("attempts", raw),
            ("endpoints", stock),
            ("forecast", extract.development(dev, backend)),
            ("windows", extract.temporal(long, backend)),
            ("annual", extract.annual(long, backend)),
        ):
            rows[table].extend({**prefix, **r} for r in values)
        extra = {s: e[backend].get("B") for s, e in dev["sites"].items()}
        for site, entry in dev["sites"].items():
            rows["development"].append(
                dict(
                    **prefix,
                    site=site,
                    status=entry[backend]["status"],
                    A=metrics["A"].get(site),
                    B=metrics["B"].get(site),
                    D=metrics["D"].get(site),
                    available_base=extra[site],
                )
            )
        good = [r for r in raw if r["status"] == "ok"]
        main = [r for r in stock if r["role"] == "main" and r["status"] == "ok"]
        bias = {
            k + "_bias": fsum(r[k + "_error"] for r in main) / 8 if len(main) == 8 else None for k in ("AGB", "BGB")
        }
        item = dict(
            **prefix,
            **repeat.outline(info, bill),
            **mae,
            **bias,
            **repeat.original.attribution(result["choices"], name, backend, result["counts"]),
            max_live=max((r["live"] for r in good), default=None),
            max_npp=max((r["npp"] for r in good), default=None),
            negative_days=sum(r["negative_days"] for r in good),
            failed_development_arms=sum(r["status"] == "failed" and r["domain"] == "development" for r in raw),
            failed_long=sum(r["status"] == "failed" and r["domain"] == "long" for r in raw),
        )
        verify(item["changed_n"] == 2 * item["development_n"], "decision denominator")
        if review.historical(key):
            match_published(item, old[(*key, backend)])
        rows["overview"].append(item)
    for kind, domain in (("validation", "development"), ("long", "long")):
        verify(
            sum(r["status"] == "ok" and r["domain"] == domain for r in attempts) == successful[kind],
            "unverified daily records",
        )


def collect(root, folder, ident, keys):
    verify(sha(repeat.choices.PLAN) == repeat.choices.PROTOCOL, "fixed decision experiment")
    anchors = review.anchors(root, ident)
    old = benchmarks(root)
    targets = repeat.targets(root, ident)
    development = tuple(targets[1])
    refs, models, learning, proof = {}, {}, {}, {}
    rows = defaultdict(list)
    rows["controls"], audit = checks(root, proof)
    initial = {(r["family"], r["task"], r["seed"]): r for r in audit["cases"]}
    for key in keys:
        paths, records, receipt, digest = review.readback(root, folder, key, ident)
        meta = records["fit"]
        folder_name = folder / review.suffix(key)
        proof[str(folder_name)] = digest
        for k, expected in receipt["receipts"].items():
            verify(str(paths[k]) not in proof, "duplicate evaluation or training report")
            proof[str(paths[k])] = expected
            if review.historical(key):
                lookup = anchors[0][str(paths[k])] if key[3] == "short" else anchors[1][key[0]][k]
                verify(expected == lookup, "earlier checkpoint or report changed")
        baseline = initial[key[:3]]
        verify(
            meta["starting"]["report"] == baseline["pre"]
            and meta["contract"]["schedule"] == baseline["full_order" if key[3] == "more" else "short_order"],
            "unpaired initialization or order",
        )
        if not review.historical(key):
            verify(
                meta["contract"]["short"] == baseline["joint"]
                and not meta["control"]
                and meta["contract"]["protocol"] == review.parents.PLAN_SHA,
                "changed short reference",
            )
        epochs, bill = extract.learning(meta, key)
        learning[key] = epochs
        rows["learning"].extend({**tag(key), **r} for r in epochs)
        timings = evidence.process_costs(meta, proof)
        archives = evidence.archive_checks(paths, records, receipt["successful"])
        rows["work"].append(accounting(key, meta, records, receipt, digest, bill, timings, archives))
        rows["batches"].extend(dict(**tag(key), lengths=k, **values) for k, values in bill["by_batch"].items())
        add_variant(rows, key, records, bill, refs, targets, paths, receipt["successful"], models, old)
        print("checked", review.suffix(key).as_posix(), flush=True)
    for key, curve in learning.items():
        if key[-1] == "more":
            rows["loss_change"].append(dict(**tag(key), **extract.change(learning[key[:3] + ("short",)], curve)))
    return rows, models, proof, development


def validate_tables(rows):
    required = dict(
        budget=4,
        controls=8,
        overview=120,
        work=60,
        learning=480,
        loss_change=24,
        attempts=4080,
        endpoints=1200,
        development=960,
        status=960,
        counts=480,
        pairs=576,
        sites=4320,
        robust=144,
        decisions=1152,
        stocks=1536,
    )
    for name, n in required.items():
        verify(len(rows[name]) == n, "missing rows: " + name)
    historical = [r for r in rows["work"] if r["historical"]]
    verify(
        sum(x["prefix_processes"] for x in historical) == 8
        and fsum(x["prefix_cpu_s"] for x in historical) == 16261.0625,
        "historical interrupted costs",
    )
    fresh = [r for r in rows["work"] if not r["historical"]]
    for mode, n, steps, examples, years in (("more", 24, 13080, 26100, 156600), ("extended", 8, 11600, 23200, 196800)):
        group = [r for r in fresh if r["mode"] == mode]
        verify(
            len(group) == n
            and sum(x["updates"] for x in group) == steps
            and sum(x["examples"] for x in group) == examples
            and sum(x["years"] for x in group) == years,
            "new training budget",
        )
    verify(all(r["last_clock"] is None or r["live"] < 1e-8 for r in rows["attempts"]), "carbon balance")
    verify(
        len(rows["choices"]) == 3 * sum(r["development_n"] for r in rows["overview"])
        and len(rows["terms"]) == 3 * len(rows["choices"]),
        "incomplete decision experiment",
    )
    verify(
        len(rows["annual"]) == 48 * sum(r["status"] == "ok" for r in rows["endpoints"]), "incomplete 48-year archives"
    )
    verify(
        len(rows["forecast"]) == 30 * sum(r["development_n"] for r in rows["overview"])
        and len(rows["windows"]) * 2 == len(rows["annual"]),
        "incomplete channel scores",
    )
    verify(
        all(
            r["common"] + r["lost"] == r["before_n"]
            and r["common"] + r["gained"] == r["after_n"]
            and r["common"] + r["lost"] + r["gained"] <= r["planned"]
            for r in rows["decisions"]
        ),
        "unpaired choice counts",
    )
    for name, items in rows.items():
        verify(len(items) > 0 and all(tuple(row) == tuple(items[0]) for row in items), "differing columns: " + name)


def budget(rows):
    groups = []
    for mode, historical in (("short", True), ("extended", True), ("more", False), ("extended", False)):
        data = [v for v in rows["work"] if v["mode"] == mode and v["historical"] == historical]
        row = dict(mode=mode, historical=historical, models=len(data))
        for k in ("updates", "examples", "years", "clipped", "prefix_processes", "forecast_files", "forecast_bytes"):
            row[k] = sum(r[k] for r in data)
        for k in ("prefix", "training", "build", "validation", "long", "review"):
            for time in ("cpu_s", "wall_s"):
                row[k + "_" + time] = sum(v[k + "_" + time] for v in data)
        row["max_train_mib"] = max(r["training_peak_mib"] for r in data)
        groups.append(row)
    return groups


def run(args):
    cpu, wall = process_time(), perf_counter()
    proc, ident = runtime(args)
    ids = identity(args)
    review.parents.check_runtime(args, ids)
    source = scripts(SOURCES)
    protocol = review.assess.protocol_digest()
    rows, models, proof, dev = collect(args.root, args.review, ident, review.GRID)
    rows.update(compare.tables(models, development=dev, main=window_long.MAIN))
    rows["decisions"] = decision.decision_rows(rows, dev)
    rows["stocks"] = decision.stock_rows(rows)
    rows["budget"] = budget(rows)
    validate_tables(rows)
    verify(
        source == scripts(SOURCES)
        and review.assess.protocol_digest() == protocol
        and all(sha(Path(p) / "run.json") == v for p, v in proof.items()),
        "batch results changed during review",
    )
    tables = repeat.scale.export(args.output, rows)
    record = dict(
        **ids,
        runtime=ident,
        source=source,
        protocol=protocol,
        proof=proof,
        counts={k: len(v) for k, v in rows.items()},
        development=dev,
        main=window_long.MAIN,
        historical_scores=PUBLISHED,
        cpu_s=process_time() - cpu,
        wall_s=perf_counter() - wall,
        peak_mib=proc.memory_info().peak_wset / 2**20,
    )
    write(args.output / "run.json", record)
    write(args.output / "complete.json", dict(run=sha(args.output / "run.json"), **tables))
    print(record["counts"], record["cpu_s"], record["wall_s"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "review", "cache", "output"):
        parser.add_argument("--" + k, type=Path, required=True)
    parser.add_argument("--cpu", type=int, required=True)
    run(parser.parse_args())
