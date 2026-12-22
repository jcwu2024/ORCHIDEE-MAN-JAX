"""Paired B27 CO2 response report, reusing the sealed B23 legacy readback."""

import argparse
import csv
import math
import os
from itertools import product
from pathlib import Path
from time import perf_counter, process_time


def options():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "cache", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--baseline", required=True)
    parser.add_argument("--cpu", type=int, required=True)
    return parser.parse_args()


# ruff: noqa: E402
if __name__ == "__main__":
    import psutil

    args = options()
    os.environ.update(
        PJRT_NPROC="1",
        JAX_ENABLE_X64="1",
        JAX_PLATFORMS="cpu",
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
    )
    psutil.Process().cpu_affinity([args.cpu])

from . import bridge_enrich_response_report as b23
from . import bridge_trial_co2 as trial
from .compact_audit import array_sha, read_json, sha
from .delivery_capture import verify
from .fit_horizon import write
from .fit_water import identity, scripts
from .spatial_evidence import close, digest

forecast = trial.forecast
paired = b23.paired
SEEDS, BACKENDS, FACTORS = forecast.SEEDS, forecast.BACKENDS, forecast.FACTORS
GROUPS, OBS, YEARS = forecast.GROUPS, forecast.OBS, forecast.YEARS
SITE_KEYS, PAIR_KEYS = b23.SITE_KEYS, b23.PAIR_KEYS
ATTEMPT_KEYS = ("group", "kind", "seed", "backend", "factor", "site")
OLD_TABLES = ("annual", "stations", "attempts")
TEXT = frozenset(
    (
        "group",
        "kind",
        "backend",
        "factor",
        "site",
        "channel",
        "unit",
        "teacher_status",
        "physical_status",
        "model_status",
        "physical_reason",
        "model_reason",
        "base_model_status",
        "base_model_reason",
        "daily",
        "final",
        "target",
        "overlap_status",
    )
)
BOOL = frozenset(
    (
        "zero_control",
        "physical_available",
        "model_available",
        "physical_verified",
        "response_available",
        "response_verified",
        "informative",
        "same_direction",
        "informative_reversal",
        "informative_zero",
        "overlap_passed",
    )
)
INT = frozenset(
    (
        "seed",
        "year",
        "informative_years",
        "small_change_years",
        "correct_years",
        "reversal_years",
        "zero_predicted_years",
        "negative_days",
        "last_clock",
    )
)


def location(root, name, baseline):
    verify(name != baseline, "distinct trial CO2 comparison names")
    trial.location(root, name, SEEDS[0])
    trial.location(root, baseline, SEEDS[0])
    return Path(root) / trial.BASE / name / "co2_report" / baseline


def source_ids():
    return trial.source_ids() | b23.source_ids() | scripts(("bridge_trial_co2_report",))


def parse(row):
    result = {}
    for k, v in row.items():
        if not v:
            result[k] = None
        elif k in TEXT:
            result[k] = v
        elif k in BOOL:
            verify(v in ("True", "False"), "old B23 boolean table field")
            result[k] = v == "True"
        else:
            result[k] = int(v) if k in INT else float(v)
            verify(math.isfinite(result[k]), "finite B23 sealed metric")
    return result


def grid(rows, keys, expected):
    indexed = {tuple(r[k] for k in keys): r for r in rows}
    verify(len(indexed) == len(rows) and set(indexed) == expected, "complete planned CO2 table grid")
    return indexed


def expected_grid(groups, names):
    attempts, stations, annual = set(), set(), set()
    for group, sites in groups.items():
        for name, seed, backend, factor, site in product(names, SEEDS, BACKENDS, FACTORS, sites):
            attempts.add((group, name, seed, backend, factor, site))
            for channel in OBS:
                key = group, name, seed, backend, factor, channel, site
                stations.add(key)
                annual.update((*key, year) for year in YEARS)
    return dict(attempts=attempts, stations=stations, annual=annual)


def validate_tables(tables, groups, names):
    keys = dict(attempts=ATTEMPT_KEYS, stations=(*SITE_KEYS, "site"), annual=(*SITE_KEYS, "site", "year"))
    expected = expected_grid(groups, names)
    return {name: grid(tables[name], keys[name], expected[name]) for name in OLD_TABLES}


def old_report(root, context, ident):
    folder = b23.report_path(root)
    seal = read_json(folder / "complete.json")
    record = read_json(folder / "run.json", seal["run"])
    verify(
        seal == dict(run=seal["run"], tables=record["tables"], group="train")
        and record["format"] == 1
        and record["runtime"] == ident
        and record["source"] == b23.source_ids()
        and record["plan"] == forecast.protocol_digest()
        and record["groups"] == context["groups"]
        and record["inputs"] == context["proof"]
        and record["b18"] == context["b18"]
        and tuple(record["seeds"]) == SEEDS
        and tuple(record["kinds"]) == trial.OLD,
        "unchanged complete B23 legacy CO2 readback",
    )
    tables, proofs = {}, {}
    for name in OLD_TABLES:
        filename = f"BRIDGE_ENRICH_RESPONSE_{name.upper()}.tsv"
        proof = record["tables"][filename]
        path = folder / filename
        verify(digest(path) == proof["sha256"], "B23 legacy table seal")
        with path.open(encoding="utf8", newline="") as stream:
            tables[name] = [parse(r) for r in csv.DictReader(stream, delimiter="\t")]
        verify(len(tables[name]) == proof["rows"], "B23 legacy table count")
        proofs[name] = dict(path=str(path), **proof)
    validate_tables(tables, context["groups"], trial.OLD)
    return (
        record,
        tables,
        dict(path=str(folder), run=seal["run"], tables=proofs, cpu_s=record["cpu_s"], wall_s=record["wall_s"]),
    )


def exposure(kind, seed, model, context):
    _, meta, ck, _ = model
    diagnostic = trial.diagnostic_scope(kind, meta, ck, context)
    return {
        site: dict(
            training_years=years,
            diagnostic_years=6,
            changed_co2_training=False,
            long_record_diagnostic=site in context["groups"]["short"] and years == 24,
        )
        for site, years in diagnostic.items()
    }


def annotate(rows, kind, seed, model, context):
    info = exposure(kind, seed, model, context)
    for row in rows:
        verify((row["kind"], row["seed"]) == (kind, seed), "trial CO2 model rows")
        row.update(info[row["site"]])


def check_legacy_attempts(rows, record):
    for row in rows:
        site, factor, backend = row["site"], row["factor"], row["backend"]
        item = record["sites"][site]
        entry = item["attempts"][factor][backend]
        ref = item["reference"][factor]
        verify(
            row["group"] == item["group"]
            and row["teacher_status"] == item["teacher"]["status"]
            and row["zero_control"] == item["zero_control"]
            and row["physical_status"] == ref["status"]
            and row["model_status"] == entry["status"]
            and row["base_model_status"] == item["attempts"]["1.0"][backend]["status"]
            and row["daily"] == entry.get("daily")
            and row["final"] == entry.get("final")
            and row["target"] == ref.get("daily"),
            "legacy B23 table matches original forecast and teacher",
        )


def legacy_model(root, name, seed, ident, context, old):
    old_record, all_rows, _ = old
    record, evidence = b23.load_model(root, context, ident, name, seed)
    verify(
        evidence == old_record["evidence"][name][str(seed)], "B23 independent readback matches original sealed forecast"
    )
    model = trial.accepted_model(root, name, seed, ident, context)
    verify(
        model[0] == Path(evidence["fit_path"]).resolve() and model[2] == evidence["fit"],
        "B23 legacy result uses accepted registered weights",
    )
    rows = {k: [dict(r) for r in all_rows[k] if (r["kind"], r["seed"]) == (name, seed)] for k in OLD_TABLES}
    check_legacy_attempts(rows["attempts"], record)
    for values in rows.values():
        annotate(values, name, seed, model, context)
    return rows, dict(**evidence, trial_proof=model[3], training_windows=model[1]["contract"]["years"]), model


def new_model(root, name, seed, ident, context):
    record, stamp = trial.sealed(root, name, seed, ident, context)
    model = trial.accepted_model(root, name, seed, ident, context)
    fit, meta, ck, proof = model
    folder = trial.location(root, name, seed)
    evidence = dict(
        path=str(folder),
        run=stamp,
        receipt=digest(folder / "complete.json"),
        fit_path=str(fit),
        fit=ck,
        fit_receipt=digest(fit / "complete.json"),
        weight_file=meta["checkpoints"][str(ck["step"])]["file"],
        trial_proof=proof,
        training_windows=meta["contract"]["years"],
        work={k: record[k] for k in ("cpu_s", "wall_s", "peak_mib", "peak_private_mib")},
        summary=record["summary"],
        storage=record["storage"],
    )
    return record, evidence, model


def collect_new(root, context, records, models):
    """Read each physical B23 site once, then use the unchanged B23 independent scorer."""
    physical = {}
    tables = {k: [] for k in OLD_TABLES}
    for group, members in context["groups"].items():
        for site in members:
            case = forecast.case_for(context, site)
            cases, configs = forecast.changed_cases(case, trial.teacher.changed_days)
            actual, references = forecast.read_labels(root, context, site, case)
            physical[site] = dict(
                group=group,
                reference=references,
                teacher_status=context["sites"][site]["status"],
                zero_control=context["sites"][site]["zero_control"],
                observed={k: array_sha(v) for k, v in actual.items()},
                configuration=configs,
            )
            for (kind, seed), record in records.items():
                item = record["sites"][site]
                verify(
                    item["case"] == case.origin["case"]
                    and item["initial"] == case.origin["initial"]
                    and item["forcing"] == case.origin["forcing"]
                    and item["configuration"] == configs
                    and item["reference"] == references,
                    "trial same B23 source and actual CO2 configuration",
                )
                results = b23.read_site(trial.location(root, kind, seed) / site, cases, actual, item)
                for backend, (metrics, arrays) in results.items():
                    annual, stations, attempts = b23.metric_rows(kind, seed, site, item, backend, metrics, arrays)
                    for label, rows in zip(OLD_TABLES, (annual, stations, attempts), strict=True):
                        annotate(rows, kind, seed, models[kind, seed], context)
                        tables[label].extend(rows)
            print(group, site, "trial CO2 read back", flush=True)
    return physical, tables


def pair_sites(stations, comparisons):
    by_model = {key: {r["site"]: r for r in rows} for key, rows in paired.group_rows(stations, SITE_KEYS).items()}
    output = []
    for candidate, control in comparisons:
        for key, entries in by_model.items():
            group, kind, seed, backend, factor, channel = key
            if kind != candidate or (control == "zero" and factor == "1.0"):
                continue
            reference = entries if control == "zero" else by_model[group, control, seed, backend, factor, channel]
            verify(entries.keys() == reference.keys(), "trial CO2 exact paired site roster")
            metrics = (
                ("response_mae",)
                if control == "zero"
                else ("absolute_mae", "response_mae")
                if factor != "1.0"
                else ("absolute_mae",)
            )
            for site, row in entries.items():
                old = reference[site]
                verify(
                    old["physical_status"] == row["physical_status"]
                    and old["zero_control"] == row["zero_control"]
                    and close(old["threshold"], row["threshold"])
                    and close(old["physical_change"], row["physical_change"])
                    and close(old["zero_mae"], row["zero_mae"]),
                    "trial CO2 same physical response",
                )
                for metric in metrics:
                    before = old["zero_mae"] if control == "zero" else old[metric]
                    after = row[metric]
                    common = before is not None and after is not None
                    output.append(
                        dict(
                            group=group,
                            comparison=f"{candidate}_vs_{control}",
                            candidate=candidate,
                            reference=control,
                            seed=seed,
                            backend=backend,
                            factor=factor,
                            channel=channel,
                            unit=row["unit"],
                            metric=metric,
                            site=site,
                            physical_status=row["physical_status"],
                            zero_control=row["zero_control"],
                            before_status=("ok" if before is not None else old["physical_status"])
                            if control == "zero"
                            else old["model_status"],
                            after_status=row["model_status"],
                            before_base_status=None if control == "zero" else old["base_model_status"],
                            after_base_status=row["base_model_status"],
                            baseline_training_years=None if control == "zero" else old["training_years"],
                            candidate_training_years=row["training_years"],
                            diagnostic_years=6,
                            before=before,
                            after=after,
                            common=common,
                            verified=common and row["physical_verified"] and old["physical_verified"],
                            difference=after - before if common else None,
                            improved=after < before if common else None,
                            worsened=after > before if common else None,
                        )
                    )
    return output


def gates(rows, comparisons):
    fields = ("group", "comparison", "seed", "backend", "factor")
    responses = [r for r in rows if r["metric"] == "response_mae" and r["channel"] in ("GPP", "NPP")]
    groups = paired.group_rows(responses, fields)
    expected = {
        (g, f"{a}_vs_{b}", i, backend, f)
        for g, (a, b), i, backend, f in product(GROUPS, comparisons, SEEDS, BACKENDS, FACTORS[1:])
    }
    verify(set(groups) == expected, "trial CO2 group, seed, entrance and concentration gate grid")
    gate = []
    for key, entries in groups.items():
        channels = {r["channel"]: r for r in entries}
        verify(len(entries) == len(channels) == 2 and set(channels) == {"GPP", "NPP"}, "same distinct gate channels")
        row = dict(**paired.group_header(key, fields), planned=GROUPS[key[0]], primary=key[-1] == "1.2")
        for channel, values in channels.items():
            row.update({channel + "_" + k: values[k] for k in ("common", "verified", "improved", "passed")})
        row["passed"] = all(r["passed"] for r in channels.values())
        gate.append(row)
    stable = []
    for key, entries in paired.group_rows(gate, ("group", "comparison", "factor")).items():
        verify(
            len(entries) == 4 and {(r["seed"], r["backend"]) for r in entries} == set(product(SEEDS, BACKENDS)),
            "each seed and entry independently assessed",
        )
        strict = sum(r["passed"] for r in entries if r["backend"] == "strict")
        signed = sum(r["passed"] for r in entries if r["backend"] == "signed")
        stable.append(
            dict(
                **paired.group_header(key, ("group", "comparison", "factor")),
                planned=GROUPS[key[0]],
                primary=key[-1] == "1.2",
                strict_seeds_passed=strict,
                signed_seeds_passed=signed,
                stable=strict == signed == len(SEEDS),
            )
        )
    combined = []
    for key, rows in paired.group_rows(stable, ("comparison", "factor")).items():
        verify(
            set(r["group"] for r in rows) == set(GROUPS) and len(rows) == len(GROUPS),
            "trial CO2 both diagnostic groups",
        )
        combined.append(
            dict(
                **paired.group_header(key, ("comparison", "factor")),
                primary=key[-1] == "1.2",
                **{g + "_stable": next(r["stable"] for r in rows if r["group"] == g) for g in GROUPS},
                stable=all(r["stable"] for r in rows),
            )
        )
    return gate, stable, combined


def tables(rows, groups, candidate, baseline):
    names = baseline, candidate
    validate_tables(rows, groups, names)
    comparisons = ((candidate, baseline), (candidate, "zero"), (baseline, "zero"))
    pairs = pair_sites(rows["stations"], comparisons)
    pair_summary = b23.pair_summary(pairs)
    gate, stable, combined = gates(pair_summary, comparisons)
    return dict(
        **rows,
        summary=b23.summary(rows["stations"]),
        pair_sites=pairs,
        pair_summary=pair_summary,
        gates=gate,
        stable=stable,
        factor_gates=combined,
    )


def save(folder, tables):
    proofs = {}
    for name, rows in tables.items():
        verify(rows, "nonempty trial CO2 table")
        path = folder / f"BRIDGE_TRIAL_CO2_{name.upper()}.tsv"
        fields = list(dict.fromkeys(k for row in rows for k in row))
        with path.open("x", encoding="utf8", newline="") as stream:
            writer = csv.DictWriter(stream, fields, delimiter="\t", lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        proofs[path.name] = dict(rows=len(rows), sha256=digest(path))
    return proofs


def run(args):
    start, wall = process_time(), perf_counter()
    root = args.root.resolve()
    verify(
        args.output.resolve() == location(root, args.name, args.baseline).resolve()
        and not args.output.exists()
        and sha(trial.PLAN) == trial.PLAN_SHA,
        "fresh registered trial CO2 report",
    )
    proc, ident, worktree = forecast.b16.environment(args)
    context = forecast.load_inputs(root, ident)
    context["data"].cache_size = 1
    source = source_ids()
    names = args.baseline, args.name
    old = old_report(root, context, ident) if set(names) & set(trial.OLD) else None
    records, models, evidence = {}, {}, {}
    rows = {k: [] for k in OLD_TABLES}
    for name, seed in product(names, SEEDS):
        if name in trial.OLD:
            legacy, info, model = legacy_model(root, name, seed, ident, context, old)
            for k, values in legacy.items():
                rows[k].extend(values)
        else:
            record, info, model = new_model(root, name, seed, ident, context)
            records[name, seed] = record
        evidence[f"{name}/{seed}"], models[name, seed] = info, model
    if records:
        physical, new_rows = collect_new(root, context, records, models)
        for k, values in new_rows.items():
            rows[k].extend(values)
        if old:
            verify(physical == old[0]["physical"], "new trial readback uses exact B23 legacy physical labels")
    else:
        physical = old[0]["physical"]
    result = tables(rows, context["groups"], args.name, args.baseline)
    result["training_exposure"] = [
        dict(kind=name, seed=seed, group=g, site=s, **e)
        for (name, seed), model in models.items()
        for g, sites in context["groups"].items()
        for s, e in exposure(name, seed, model, context).items()
        if s in sites
    ]
    result["cost"] = [dict(kind=name, seed=seed, **evidence[f"{name}/{seed}"]["work"]) for name, seed in models]
    final = forecast.load_inputs(root, ident)
    verify(
        final["proof"] == context["proof"]
        and final["groups"] == context["groups"]
        and source_ids() == source
        and sha(trial.PLAN) == trial.PLAN_SHA
        and proc.cpu_affinity() == [args.cpu],
        "unchanged trial CO2 report references and source",
    )
    for proof in evidence.values():
        folder, fit = Path(proof["path"]), Path(proof["fit_path"])
        verify(
            digest(folder / "run.json") == proof["run"]
            and digest(folder / "complete.json") == proof["receipt"]
            and digest(fit / "run.json") == proof["fit"]["report"]
            and digest(fit / "complete.json") == proof["fit_receipt"]
            and digest(fit / proof["weight_file"]) == proof["fit"]["weights"],
            "unchanged trial CO2 prediction and fit seals",
        )
    if old:
        proof = old[2]
        verify(
            digest(Path(proof["path"]) / "run.json") == proof["run"]
            and all(digest(Path(t["path"])) == t["sha256"] for t in proof["tables"].values()),
            "unchanged B23 legacy readback tables",
        )
    args.output.mkdir(parents=True, exist_ok=False)
    seals = save(args.output, result)
    memory = proc.memory_info()
    record = dict(
        **identity(args),
        format=1,
        group="train",
        runtime=ident,
        worktree=worktree,
        plan=trial.PLAN_SHA,
        reference_plan=forecast.PLAN_SHA,
        source=source,
        groups=context["groups"],
        inputs=context["proof"],
        physical=physical,
        candidate=args.name,
        baseline=args.baseline,
        evidence=evidence,
        legacy_readback=old[2] if old else None,
        factor_gates=result["factor_gates"],
        tables=seals,
        cpu_s=process_time() - start,
        wall_s=perf_counter() - wall,
        peak_mib=memory.peak_wset / 2**20,
        peak_private_mib=memory.peak_pagefile / 2**20,
    )
    write(args.output / "run.json", record)
    write(args.output / "complete.json", dict(run=digest(args.output / "run.json"), tables=seals, group="train"))
    print("complete", args.name, args.baseline, record["factor_gates"], flush=True)
    return record


if __name__ == "__main__":
    run(args)
