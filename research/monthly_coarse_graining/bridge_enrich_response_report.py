"""Independent B23 annual carbon and CO2-response readback with frozen group denominators."""

import argparse
import csv
import os
from pathlib import Path
from time import perf_counter, process_time


def options(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "cache", "output"):
        cli.add_argument("--" + key, type=Path, required=True)
    cli.add_argument("--cpu", type=int, required=True)
    return cli.parse_args(argv)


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

import numpy as np

from . import bridge_enrich_response as forecast
from . import bridge_weak as b16
from . import bridge_weak_report as paired
from . import compact_package as package
from . import seed_assess, window_review
from . import weak_directions as weak
from .compact_audit import array_sha, read_json
from .compact_run import OBS, PARAMS
from .confirm_inputs import worktree_identity
from .delivery_capture import verify
from .fit_horizon import write
from .fit_water import identity, scripts
from .spatial_evidence import close, digest

SITE_KEYS = ("group", "kind", "seed", "backend", "factor", "channel")
PAIR_KEYS = ("group", "comparison", "seed", "backend", "factor", "channel", "metric")
METRICS = (
    "absolute_mae",
    "absolute_bias",
    "absolute_rmse",
    "response_mae",
    "response_bias",
    "response_rmse",
    "zero_mae",
    "physical_change",
    "forecast_change",
)
COMPARISONS = (("enrich", "joint"), ("enrich", "zero"), ("joint", "zero"))


def report_path(root):
    return Path(root) / forecast.BASE / "response/report"


def source_ids():
    return (
        forecast.source_ids("joint")
        | forecast.source_ids("enrich")
        | scripts(("bridge_enrich_response_report", "bridge_weak_report", "weak_directions_compare", "window_review"))
    )


def load_model(root, context, ident, kind, seed):
    folder = forecast.forecast_path(root, kind, seed)
    record, run_digest = weak.complete_report(folder)
    verify(
        read_json(folder / "complete.json") == forecast.seal(kind, seed, run_digest)
        and record["kind"] == kind
        and record["seed"] == seed
        and record["format"] == 1
        and record["group"] == "train"
        and record["source"] == forecast.source_ids(kind)
        and record["plan"] == forecast.protocol_digest()
        and record["runtime"] == ident
        and record["environment"] == forecast.ENV
        and record["physics"] == worktree_identity()["physics"]
        and record["backend"] == "cpu"
        and record["precision"] == "float64"
        and record["parameters"] == list(PARAMS)
        and record["channels"] == list(OBS)
        and record["factors"] == list(forecast.FACTORS)
        and record["years"] == list(forecast.YEARS),
        "B23 sealed forecast identity",
    )
    forecast.check_scope(record, context)
    fit, meta, ck, proof = forecast.fit_identity(root, context, ident, record["physics"], kind, seed)
    verify(
        Path(record["fit_path"]).resolve() == fit
        and record["training"] == proof
        and all(record[k] == v for k, v in seed_assess.fingerprints(ck, record["physics"]).items())
        and record["summary"] == forecast.summary(record)
        and record["storage"] == forecast.storage(folder),
        "B23 forecast source, checkpoint and completeness",
    )
    return record, dict(
        path=str(folder.resolve()),
        run=run_digest,
        receipt=digest(folder / "complete.json"),
        fit_path=str(fit),
        fit=ck,
        fit_receipt=proof["receipt"],
        weight_file=meta["checkpoints"]["232"]["file"],
        source=record["source"],
        summary=record["summary"],
        storage=record["storage"],
        work={k: record[k] for k in ("cpu_s", "wall_s", "peak_mib", "peak_private_mib")},
    )


def read_site(folder, cases, actual, item):
    """Recompute daily/terminal checks, overlap and all annual values from the stored arrays."""
    predicted = {b: {} for b in forecast.BACKENDS}
    files = {b: set() for b in forecast.BACKENDS}
    for key, entry in item["attempts"].items():
        verify(set(entry) == set(forecast.BACKENDS) | {"comparison"}, "B23 attempt grid")
        outcomes = {}
        for backend in forecast.BACKENDS:
            attempt = entry[backend]
            verify(
                all(np.isfinite(attempt[k]) and attempt[k] >= 0 for k in ("attempt_cpu_s", "attempt_wall_s")),
                "B23 retained attempt cost",
            )
            outcomes[backend] = daily, final, _ = window_review.prediction(
                folder / backend, key, attempt, cases[key], backend
            )
            if daily is None:
                continue
            verify(
                daily["obs"].shape == (forecast.DAYS, len(OBS)) and int(final["column.clock"]) == 140160,
                "B23 complete six-year terminal clock",
            )
            files[backend].update((f"{key}.npz", f"{key}-end.npz"))
            predicted[backend][key] = daily["obs"]
        verify(close(weak.overlap(**outcomes), entry["comparison"]), "B23 strict/signed overlap readback")
    results = {}
    for backend in forecast.BACKENDS:
        verify(
            {p.name for p in (folder / backend).iterdir()} == files[backend], "B23 success/failure archive inventory"
        )
        stored = item[backend]
        metrics, arrays = forecast.scores(actual, predicted[backend])
        previous = package.read_npz(folder / f"{backend}-response.npz", stored["archive"])
        verify(set(previous) == set(arrays), "B23 response archive roster")
        for key, value in arrays.items():
            np.testing.assert_array_equal(previous[key], value)
        verify(close(metrics, stored["metrics"]), "B23 annual score readback")
        results[backend] = metrics, {k: v for k, v in arrays.items() if ".daily." not in k}
    return results


def optional(values, year, channel):
    return None if values is None else float(values[year, channel])


def difference(left, right):
    return None if left is None or right is None else left - right


def magnitude(value):
    return None if value is None else abs(value)


def metric_rows(kind, seed, site, item, backend, metrics, arrays):
    """Keep all planned annual rows, even when either physical labels or model attempts fail."""
    annual, stations, attempts = [], [], []
    prefix = dict(group=item["group"], kind=kind, seed=seed, backend=backend, site=site)
    for factor in forecast.FACTORS:
        entry = item["attempts"][factor]
        attempt, reference = entry[backend], item["reference"][factor]
        physical, model = arrays.get("physical.annual." + factor), arrays.get("forecast.annual." + factor)
        actual_change, model_change = (
            arrays.get("physical.response." + factor),
            arrays.get("forecast.response." + factor),
        )
        base_attempt = item["attempts"]["1.0"][backend]["status"]
        verify(
            (physical is not None) == (reference["status"] == "admitted")
            and (model is not None) == (attempt["status"] == "ok")
            and (model_change is not None) == (factor != "1.0" and model is not None and base_attempt == "ok"),
            "B23 annual availability and concentration attempts",
        )
        header = dict(
            **prefix,
            factor=factor,
            teacher_status=item["teacher"]["status"],
            zero_control=item["zero_control"],
            physical_status=reference["status"],
            model_status=attempt["status"],
            physical_reason=reference.get("reason"),
            model_reason=attempt.get("reason"),
            base_model_status=base_attempt,
            base_model_reason=item["attempts"]["1.0"][backend].get("reason"),
            physical_available=physical is not None,
            model_available=model is not None,
            physical_verified=physical is not None and (factor == "1.0" or item["zero_control"]),
            response_available=actual_change is not None and model_change is not None,
            response_verified=actual_change is not None and model_change is not None and item["zero_control"],
        )
        attempts.append(
            dict(
                **header,
                daily=attempt.get("daily"),
                final=attempt.get("final"),
                target=reference.get("daily"),
                negative_days=len(attempt["negative"]) if "negative" in attempt else None,
                last_clock=attempt.get("last_clock"),
                cpu_s=attempt["attempt_cpu_s"],
                wall_s=attempt["attempt_wall_s"],
                overlap_status=entry["comparison"]["status"],
                overlap_passed=entry["comparison"].get("passed"),
                overlap_max_abs=entry["comparison"].get("max_abs"),
            )
        )
        for i, name in enumerate(OBS):
            key = dict(**header, channel=name, unit=forecast.UNITS[name])
            score = metrics[factor][name]
            stations.append(dict(**key, **score))
            for j, year in enumerate(forecast.YEARS):
                a, p = optional(physical, j, i), optional(model, j, i)
                d, q = optional(actual_change, j, i), optional(model_change, j, i)
                err, response_err = difference(p, a), difference(q, d)
                informative = None if d is None else abs(d) >= score["threshold"]
                same = None if d is None or q is None else bool(np.sign(d) == np.sign(q))
                annual.append(
                    dict(
                        **key,
                        year=year,
                        physical=a,
                        forecast=p,
                        absolute_error=err,
                        absolute_abs_error=magnitude(err),
                        physical_change=d,
                        forecast_change=q,
                        response_error=response_err,
                        response_abs_error=magnitude(response_err),
                        zero_response_abs_error=magnitude(d),
                        threshold=score["threshold"],
                        informative=informative,
                        same_direction=same,
                        informative_reversal=None if same is None else bool(informative and d * q < 0),
                        informative_zero=None if same is None else bool(informative and q == 0),
                    )
                )
    return annual, stations, attempts


def collect(root, context, records):
    from . import bridge_enrich_reference as teacher

    physical, annual, stations, attempts = {}, [], [], []
    for group, members in context["groups"].items():
        for site in members:
            case = forecast.case_for(context, site)
            cases, configs = forecast.changed_cases(case, teacher.changed_days)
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
                    "B23 common original case, concentration, parameter and target receipts",
                )
                results = read_site(forecast.forecast_path(root, kind, seed) / site, cases, actual, item)
                for backend, (metrics, arrays) in results.items():
                    a, s, t = metric_rows(kind, seed, site, item, backend, metrics, arrays)
                    annual.extend(a)
                    stations.extend(s)
                    attempts.extend(t)
            print(group, site, "read back", flush=True)
    return physical, annual, stations, attempts


def slots(group, rows):
    required = forecast.GROUPS[group]
    verify(len(rows) == len({r["site"] for r in rows}) == required, "B23 planned group denominator")
    return required


def summary(stations):
    output = []
    for key, rows in paired.group_rows(stations, SITE_KEYS).items():
        result = dict(
            **paired.group_header(key, SITE_KEYS),
            unit=rows[0]["unit"],
            planned=slots(key[0], rows),
            physical_available=sum(r["physical_available"] for r in rows),
            physical_verified=sum(r["physical_verified"] for r in rows),
            model_available=sum(r["model_available"] for r in rows),
            absolute_available=sum(r["absolute_mae"] is not None for r in rows),
            response_available=sum(r["response_available"] for r in rows),
            response_verified=sum(r["response_verified"] for r in rows),
            zero_controls=sum(r["zero_control"] for r in rows),
        )
        for metric in METRICS:
            result.update(paired.statistics(rows, metric, metric))
        for metric in (
            "informative_years",
            "small_change_years",
            "correct_years",
            "reversal_years",
            "zero_predicted_years",
        ):
            points = [r[metric] for r in rows if r[metric] is not None]
            result[metric + "_sites"] = len(points)
            result[metric] = sum(points) if points else None
        output.append(result)
    return output


def pair_sites(stations):
    by_model = {key: {r["site"]: r for r in rows} for key, rows in paired.group_rows(stations, SITE_KEYS).items()}
    output = []
    for candidate, control in COMPARISONS:
        for key, entries in by_model.items():
            group, kind, seed, backend, factor, channel = key
            if kind != candidate or (control == "zero" and factor == "1.0"):
                continue
            reference = entries if control == "zero" else by_model[group, control, seed, backend, factor, channel]
            verify(entries.keys() == reference.keys(), "B23 unchanged paired station roster")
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
                    and close(old["physical_change"], row["physical_change"])
                    and close(old["zero_mae"], row["zero_mae"]),
                    "B23 equivalent physical target in paired comparison",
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


def pair_summary(rows):
    output = []
    for key, group in paired.group_rows(rows, PAIR_KEYS).items():
        planned = slots(key[0], group)
        common = [r for r in group if r["common"]]
        verified = sum(r["verified"] for r in common)
        improved = sum(r["improved"] for r in common)
        worsened = sum(r["worsened"] for r in common)
        row = dict(
            **paired.group_header(key, PAIR_KEYS),
            candidate=group[0]["candidate"],
            reference=group[0]["reference"],
            unit=group[0]["unit"],
            planned=planned,
            common=len(common),
            verified=verified,
            improved=improved,
            worsened=worsened,
            tied=len(common) - improved - worsened,
            minimum_improved=planned // 2 + 1,
        )
        for metric in ("before", "after"):
            row.update(paired.statistics(group, metric, metric + "_all"))
            row.update(paired.statistics(common, metric, metric + "_common"))
        row.update(paired.statistics(common, "difference", "difference"))
        row["passed"] = (
            len(common) == verified == planned
            and row["after_common_mean"] < row["before_common_mean"]
            and improved >= row["minimum_improved"]
        )
        output.append(row)
    return output


def gates(rows):
    fields = ("group", "comparison", "seed", "backend", "factor")
    responses = [r for r in rows if r["metric"] == "response_mae" and r["channel"] in ("GPP", "NPP")]
    groups = paired.group_rows(responses, fields)
    expected = {
        (group, f"{a}_vs_{b}", seed, backend, factor)
        for group in forecast.GROUPS
        for a, b in COMPARISONS
        for seed in forecast.SEEDS
        for backend in forecast.BACKENDS
        for factor in forecast.FACTORS[1:]
    }
    verify(set(groups) == expected, "B23 complete group, model, seed, entry and CO2 response grid")
    gate = []
    for key, entries in groups.items():
        channels = {r["channel"]: r for r in entries}
        verify(
            len(entries) == len(channels) == 2 and set(channels) == {"GPP", "NPP"}, "B23 distinct carbon gate channels"
        )
        row = dict(**paired.group_header(key, fields), planned=forecast.GROUPS[key[0]], primary=key[-1] == "1.2")
        for channel in ("GPP", "NPP"):
            r = channels[channel]
            row.update({channel + "_" + k: r[k] for k in ("common", "verified", "improved", "passed")})
        row["passed"] = all(r["passed"] for r in channels.values())
        gate.append(row)
    stable = []
    for key, entries in paired.group_rows(gate, ("group", "comparison", "factor")).items():
        verify(
            len(entries) == 4
            and {(r["seed"], r["backend"]) for r in entries}
            == {(s, b) for s in forecast.SEEDS for b in forecast.BACKENDS},
            "B23 independent seeds and signed/strict gates",
        )
        strict = sum(r["passed"] for r in entries if r["backend"] == "strict")
        signed = sum(r["passed"] for r in entries if r["backend"] == "signed")
        stable.append(
            dict(
                **paired.group_header(key, ("group", "comparison", "factor")),
                planned=forecast.GROUPS[key[0]],
                primary=key[-1] == "1.2",
                strict_seeds_passed=strict,
                signed_seeds_passed=signed,
                stable=strict == signed == len(forecast.SEEDS),
            )
        )
    return gate, stable


def tables(annual, stations, attempts):
    n = (
        len(forecast.KINDS)
        * len(forecast.SEEDS)
        * len(forecast.BACKENDS)
        * sum(forecast.GROUPS.values())
        * len(forecast.FACTORS)
    )
    station_keys = (*SITE_KEYS, "site")
    attempt_keys = ("group", "kind", "seed", "backend", "factor", "site")
    verify(
        len(attempts) == len(paired.group_rows(attempts, attempt_keys)) == n
        and len(stations) == len(paired.group_rows(stations, station_keys)) == n * len(OBS)
        and len(annual)
        == len(paired.group_rows(annual, (*station_keys, "year")))
        == n * len(OBS) * len(forecast.YEARS),
        "B23 complete planned annual, station and attempt tables",
    )
    pairs = pair_sites(stations)
    comparisons = pair_summary(pairs)
    gate, stable = gates(comparisons)
    return dict(
        annual=annual,
        stations=stations,
        attempts=attempts,
        summary=summary(stations),
        pair_sites=pairs,
        pair_summary=comparisons,
        gates=gate,
        stable=stable,
    )


def save_tables(folder, data):
    seals = {}
    for name, rows in data.items():
        verify(bool(rows), "B23 nonempty table " + name)
        path = folder / f"BRIDGE_ENRICH_RESPONSE_{name.upper()}.tsv"
        with path.open("x", encoding="utf8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]), delimiter="\t", lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        seals[path.name] = dict(rows=len(rows), sha256=digest(path))
    return seals


def run(args):
    start, wall = process_time(), perf_counter()
    verify(args.output.resolve() == report_path(args.root).resolve() and not args.output.exists(), "B23 fresh report")
    proc, ident, worktree = b16.environment(args)
    context = forecast.load_inputs(args.root, ident)
    source = source_ids()
    records, evidence = {}, {}
    for kind in forecast.KINDS:
        evidence[kind] = {}
        for seed in forecast.SEEDS:
            record, proof = load_model(args.root, context, ident, kind, seed)
            records[kind, seed] = record
            evidence[kind][str(seed)] = proof
            if kind == "enrich":
                old = records["joint", seed]
                verify(
                    record["training"]["joint"] == old["training"]["fit"]
                    and record["training"]["starting"] == old["training"]["starting"],
                    "B23 same-seed B10 joint comparison",
                )
    physical, annual, stations, attempts = collect(args.root, context, records)
    data = tables(annual, stations, attempts)
    for models in evidence.values():
        for proof in models.values():
            folder, fit = Path(proof["path"]), Path(proof["fit_path"])
            verify(
                digest(folder / "run.json") == proof["run"]
                and digest(folder / "complete.json") == proof["receipt"]
                and digest(fit / "run.json") == proof["fit"]["report"]
                and digest(fit / "complete.json") == proof["fit_receipt"]
                and digest(fit / proof["weight_file"]) == proof["fit"]["weights"],
                "B23 forecast or training seal changed",
            )
    final = forecast.load_inputs(args.root, ident)
    verify(
        final["proof"] == context["proof"] and final["groups"] == context["groups"] and source_ids() == source,
        "B23 frozen reference or source changed",
    )
    args.output.mkdir(parents=True, exist_ok=False)
    seals = save_tables(args.output, data)
    record = dict(
        **identity(args),
        format=1,
        group="train",
        runtime=ident,
        worktree=worktree,
        plan=forecast.protocol_digest(),
        source=source,
        groups=context["groups"],
        inputs=context["proof"],
        b18=context["b18"],
        evidence=evidence,
        physical=physical,
        seeds=list(forecast.SEEDS),
        kinds=list(forecast.KINDS),
        tables=seals,
        cpu_s=process_time() - start,
        wall_s=perf_counter() - wall,
        peak_mib=proc.memory_info().peak_wset / 2**20,
        peak_private_mib=proc.memory_info().peak_pagefile / 2**20,
    )
    write(args.output / "run.json", record)
    verify(all(digest(args.output / name) == proof["sha256"] for name, proof in seals.items()), "B23 table seal")
    write(args.output / "complete.json", dict(run=digest(args.output / "run.json"), tables=seals, group="train"))
    return record


if __name__ == "__main__":
    run(cli)
