"""B24b independent autonomous LAI and allocation-response readback against frozen B10 joint."""

import argparse
import os
from pathlib import Path
from time import perf_counter, process_time


def options(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "cache", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--cpu", type=int, required=True)
    parser.add_argument("--kind", choices=("report",), default="report")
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

import numpy as np

from . import bridge_canopy_probe as canopy
from . import bridge_canopy_report as annual
from . import bridge_direction_weak as direction
from . import bridge_leaf_probe as probe
from . import bridge_weak_report as paired
from . import weak_directions as weak
from . import window_review
from .compact_audit import array_sha, read_json
from .confirm_inputs import worktree_identity
from .delivery_capture import verify
from .fit_horizon import write
from .fit_water import identity, scripts
from .spatial_evidence import close, digest

KINDS = ("joint", *probe.NAMES)
METRICS = ("lai_mae", "wrong_layer_rate", "base_gpp_mae", "alloc_response_gpp_mae")
COMPARISONS = (("leaf_pair", "joint"), ("leaf", "joint"), ("leaf_pair", "leaf"))
KEYS = ("group", "kind", "seed", "backend", "period")
PAIR_KEYS = ("group", "comparison", "seed", "backend", "period", "metric")


def report_path(root):
    return Path(root) / probe.BASE / "leaf/report"


def source_ids():
    return probe.source_ids() | scripts(
        ("bridge_leaf_report", "bridge_canopy_report", "window_review", "bridge_weak_report", "weak_directions_compare")
    )


def load_model(root, context, prior, baseline, ident, name, seed, key):
    folder = probe.location(root, name, seed)
    record, report_digest = weak.complete_report(folder)
    verify(
        not (folder / "failure.json").exists()
        and read_json(folder / "complete.json") == probe.seal(name, seed, report_digest)
        and record["name"] == name
        and record["seed"] == seed
        and record["source"] == probe.source_ids()
        and record["protocol"] == probe.protocol_digest()
        and record["runtime"] == ident
        and record["environment"] == probe.ENV
        and record["physics"] == worktree_identity()["physics"]
        and record["backend"] == "cpu"
        and record["precision"] == "float64"
        and record["canopy"] == key
        and record["original"] == prior["original"]
        and record["arms"] == list(probe.ARMS),
        "B24b sealed forecast identity",
    )
    probe.check_scope(record, context, prior, baseline)
    fit, meta, ck, proof = probe.trial_fit(root, name, seed, ident, set(context["data"].rows), record["physics"])
    verify(
        record["fit"] == ck
        and record["fit_proof"] == proof
        and Path(record["fit_path"]).resolve() == fit
        and record["fit_receipt"] == digest(fit / "complete.json")
        and record["summary"] == probe.summary(record)
        and record["storage"] == probe.storage(folder),
        "B24b unchanged accepted trial fit or forecast completeness",
    )
    return record, dict(
        folder=str(folder.resolve()),
        report=report_digest,
        receipt=digest(folder / "complete.json"),
        fit_path=str(fit),
        fit=ck,
        fit_receipt=record["fit_receipt"],
        weight=meta["checkpoints"]["232"]["file"],
        accepted=proof,
        source=record["source"],
        summary=record["summary"],
        storage=record["storage"],
        work={k: record[k] for k in ("cpu_s", "wall_s", "peak_mib", "peak_private_mib")},
    )


def model_values(daily, backend):
    if daily is None:
        return None
    gpp = daily["leaf.half_gpp"].sum(1) if backend == "signed" else daily["obs"][:, 0]
    return dict(lai=daily["leaf.lai"], layers=daily["leaf.layers"], gpp=gpp)


def attempt_row(kind, seed, group, site, arm, backend, row, overlap, **extra):
    return dict(
        kind=kind,
        seed=seed,
        group=group,
        site=site,
        arm=arm,
        backend=backend,
        status=row["status"],
        reason=row.get("reason"),
        daily=row.get("daily"),
        final=row.get("final"),
        negative_days=len(row["negative"]) if "negative" in row else None,
        cpu_s=row.get("attempt_cpu_s"),
        wall_s=row.get("attempt_wall_s"),
        overlap_status=overlap.get("status"),
        overlap_passed=overlap.get("passed"),
        overlap_max_abs=overlap.get("max_abs"),
        **extra,
    )


def read_new_arm(folder, changed, table, entry, name, seed, group, site, arm):
    outcomes, values, attempts = {}, {}, []
    for backend in probe.BACKENDS:
        row = entry[backend]
        verify(
            all(np.isfinite(row[k]) and row[k] >= 0 for k in ("attempt_cpu_s", "attempt_wall_s")), "B24b attempt cost"
        )
        outcomes[backend] = daily, final, _ = window_review.prediction(folder / backend, arm, row, changed, backend)
        if daily is not None:
            probe.validate_trace(daily, final, changed, table, backend)
        values[backend] = model_values(daily, backend)
        attempts.append(
            attempt_row(
                name,
                seed,
                group,
                site,
                arm,
                backend,
                row,
                entry["comparison"],
                physical_daily=entry["reference"]["daily"],
                lai_observed=daily is not None,
                canopy_replay_cpu_s=None,
            )
        )
    parity = weak.overlap(**outcomes)
    verify(close(parity, entry["comparison"]), "B24b complete signed/strict daily and terminal comparison")
    return values, attempts


def read_old_arm(root, prior, baseline, site, arm, changed, table, seed, group):
    """Reuse B24a actual signed LAI and the B18 strict daily arrays, without a replay."""
    reference = prior["sites"][site]["arms"][arm]
    fields = canopy.read(root, prior, site, arm)
    verify(reference["table"] == table.tolist(), "B24a same physical layer table")
    np.testing.assert_array_equal(fields["physical_lai"][0], changed.state.plant.lai)
    physical = dict(lai=fields["physical_lai"], layers=fields["physical_layers"], gpp=fields["physical_gpp"])
    old = baseline["sites"][site]["arms"][arm]
    folder = direction.forecast_path(root, "joint", seed) / site
    outcomes, values, attempts = {}, {}, []
    for backend in probe.BACKENDS:
        row = old[backend]
        outcomes[backend] = daily, _, _ = window_review.prediction(folder / backend, arm, row, changed, backend)
        if backend == "signed":
            verify(daily is not None and reference["status"] == "ok", "B24a original signed replay")
            np.testing.assert_allclose(fields["gpp"], daily["obs"][:, 0], atol=probe.LIMIT, rtol=0)
            values[backend] = dict(lai=fields["lai"], layers=fields["layers"], gpp=fields["gpp"])
        else:
            # B18 did not save an entry LAI trace in the strict predictor.
            values[backend] = dict(lai=None, layers=None, gpp=daily["obs"][:, 0]) if daily is not None else None
        attempts.append(
            attempt_row(
                "joint",
                seed,
                group,
                site,
                arm,
                backend,
                row,
                old["comparison"],
                physical_daily=reference["reference"]["daily"],
                lai_observed=backend == "signed",
                canopy_replay_cpu_s=reference.get("cpu_s") if backend == "signed" else None,
            )
        )
    verify(close(weak.overlap(**outcomes), old["comparison"]), "B24a underlying full strict/signed daily comparison")
    return physical, values, attempts


def check_inventory(folder, item):
    for backend in probe.BACKENDS:
        expected = {
            name
            for arm, entry in item["arms"].items()
            if entry[backend]["status"] == "ok"
            for name in (f"{arm}.npz", f"{arm}-end.npz")
        }
        verify(
            {p.name for p in (folder / backend).iterdir()} == expected, "B24b recorded strict/signed archive inventory"
        )


def collect(root, context, originals, baselines, records, groups):
    physical, models, attempts = {}, {}, []
    for group, sites in groups.items():
        for site in sites:
            if site == probe.OLD_FAILURE:
                for seed in probe.SEEDS:
                    reason = baselines[seed]["sites"][site]["reason"]
                    physical[site] = None
                    for kind in KINDS:
                        for backend in probe.BACKENDS:
                            models[kind, seed, site, backend] = {}
                            for arm in probe.ARMS:
                                row = dict(status="upstream_failed", reason=reason)
                                attempts.append(
                                    attempt_row(
                                        kind,
                                        seed,
                                        group,
                                        site,
                                        arm,
                                        backend,
                                        row,
                                        row,
                                        physical_daily=None,
                                        lai_observed=False,
                                        canopy_replay_cpu_s=None,
                                    )
                                )
                continue
            case = direction.case_for(context, group, site)
            table = np.asarray(case.site.exchange.parameters["lai_light"].laitab)
            for seed in probe.SEEDS:
                old_site = baselines[seed]["sites"][site]
                stored = {}
                for kind in KINDS:
                    for backend in probe.BACKENDS:
                        models[kind, seed, site, backend] = {}
                    if kind != "joint":
                        item = records[kind, seed]["sites"][site]
                        verify(item["table"] == table.tolist(), "B24b same optical table")
                        check_inventory(probe.location(root, kind, seed) / site, item)
                for arm in probe.ARMS:
                    changed, _, _ = probe.arm_case(case, old_site, arm)
                    truth, old_values, old_rows = read_old_arm(
                        root, originals[seed], baselines[seed], site, arm, changed, table, seed, group
                    )
                    stored[arm] = truth
                    attempts.extend(old_rows)
                    for backend, values in old_values.items():
                        models["joint", seed, site, backend][arm] = values
                    for name in probe.NAMES:
                        entry = records[name, seed]["sites"][site]["arms"][arm]
                        values, new_rows = read_new_arm(
                            probe.location(root, name, seed) / site, changed, table, entry, name, seed, group, site, arm
                        )
                        attempts.extend(new_rows)
                        for backend, value in values.items():
                            models[name, seed, site, backend][arm] = value
                if site in physical:
                    for arm in probe.ARMS:
                        for field, value in stored[arm].items():
                            np.testing.assert_array_equal(physical[site][arm][field], value)
                else:
                    physical[site] = stored
            print(group, site, "read back", flush=True)
    verify(
        len(attempts) == 54 * len(KINDS) * len(probe.SEEDS) * len(probe.BACKENDS) * len(probe.ARMS),
        "B24b all planned arm and entry rows",
    )
    return physical, models, attempts


def response(arms, field):
    minus, plus = (arms.get(k) for k in ("alloc_minus", "alloc_plus"))
    if minus is None or plus is None or minus.get(field) is None or plus.get(field) is None:
        return None
    return plus[field] - minus[field]


def gpp_scores(physical, model, is_response=False):
    """Reuse B24a annual scoring; the other argument is the same autonomous series."""
    if physical is None:
        return {
            period: dict(physical_gpp=None, forecast_gpp=None, mae=None, bias=None, daily_mae=None, zero_mae=None)
            for period in annual.PERIODS
        }
    available = model is not None
    values = model if available else physical
    scores = annual.score(physical, values, values, response=is_response)
    return {
        period: dict(
            physical_gpp=row["physical_annual_gpp"],
            forecast_gpp=row["before_annual_gpp"] if available else None,
            mae=row["before_mae"] if available else None,
            bias=row["before_bias"] if available else None,
            daily_mae=row["before_daily_mae"] if available else None,
            zero_mae=row["zero_mae"],
        )
        for period, row in scores.items()
    }


def layer_scores(physical, model, period):
    if physical is None or model is None or model.get("lai") is None:
        return dict(lai_mae=None, lai_bias=None, wrong_layer_rate=None)
    selection = annual.window(*annual.PERIODS[period])
    delta = model["lai"][selection] - physical["lai"][selection]
    return dict(
        lai_mae=float(np.abs(delta).mean()),
        lai_bias=float(delta.mean()),
        wrong_layer_rate=float((model["layers"][selection] != physical["layers"][selection]).mean()),
    )


def metric_rows(physical, models, groups, attempts):
    by_attempt = {(r["kind"], r["seed"], r["site"], r["backend"], r["arm"]): r for r in attempts}
    arms, rows = [], []
    for group, sites in groups.items():
        for site in sites:
            truth = physical[site] or {}
            for kind in KINDS:
                for seed in probe.SEEDS:
                    for backend in probe.BACKENDS:
                        item = models[kind, seed, site, backend]
                        header = dict(
                            group=group,
                            kind=kind,
                            seed=seed,
                            backend=backend,
                            site=site,
                            physical_admitted=physical[site] is not None,
                        )
                        state = {arm: by_attempt[kind, seed, site, backend, arm] for arm in probe.ARMS}
                        gpp = {}
                        for arm in probe.ARMS:
                            ref, model = truth.get(arm), item.get(arm)
                            gpp[arm] = gpp_scores(ref["gpp"] if ref else None, model["gpp"] if model else None)
                            for period in annual.PERIODS:
                                arms.append(
                                    dict(
                                        **header,
                                        arm=arm,
                                        period=period,
                                        status=state[arm]["status"],
                                        reason=state[arm]["reason"],
                                        **layer_scores(ref, model, period),
                                        **gpp[arm][period],
                                    )
                                )
                        allocation = gpp_scores(response(truth, "gpp"), response(item, "gpp"), is_response=True)
                        for period in annual.PERIODS:
                            base = layer_scores(truth.get("base"), item.get("base"), period)
                            rows.append(
                                dict(
                                    **header,
                                    period=period,
                                    base_status=state["base"]["status"],
                                    minus_status=state["alloc_minus"]["status"],
                                    plus_status=state["alloc_plus"]["status"],
                                    base_reason=state["base"]["reason"],
                                    minus_reason=state["alloc_minus"]["reason"],
                                    plus_reason=state["alloc_plus"]["reason"],
                                    lai_mae=base["lai_mae"],
                                    lai_bias=base["lai_bias"],
                                    wrong_layer_rate=base["wrong_layer_rate"],
                                    base_gpp_mae=gpp["base"][period]["mae"],
                                    base_gpp_bias=gpp["base"][period]["bias"],
                                    alloc_response_gpp_mae=allocation[period]["mae"],
                                    alloc_response_gpp_bias=allocation[period]["bias"],
                                    physical_response_gpp=allocation[period]["physical_gpp"],
                                    forecast_response_gpp=allocation[period]["forecast_gpp"],
                                    zero_response_mae=allocation[period]["zero_mae"],
                                )
                            )
    return arms, rows


def slots(group, rows):
    verify(
        len(rows) == len({r["site"] for r in rows}) == probe.GROUPS[group]
        and sum(r["physical_admitted"] for r in rows) == probe.REQUIRED[group],
        "B24b original physical denominator",
    )
    return probe.GROUPS[group], probe.REQUIRED[group]


def pair_sites(rows):
    by_model = {key: {r["site"]: r for r in data} for key, data in paired.group_rows(rows, KEYS).items()}
    output = []
    for candidate, control in (*COMPARISONS, *((kind, "zero") for kind in KINDS)):
        for key, entries in by_model.items():
            group, kind, seed, backend, period = key
            if kind != candidate:
                continue
            reference = entries if control == "zero" else by_model[group, control, seed, backend, period]
            verify(entries.keys() == reference.keys(), "B24b same site roster")
            for site, row in entries.items():
                old = reference[site]
                verify(
                    old["physical_admitted"] == row["physical_admitted"]
                    and close(old["physical_response_gpp"], row["physical_response_gpp"])
                    and close(old["zero_response_mae"], row["zero_response_mae"]),
                    "B24b same physical response",
                )
                for metric in ("alloc_response_gpp_mae",) if control == "zero" else METRICS:
                    before = old["zero_response_mae"] if control == "zero" else old[metric]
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
                            period=period,
                            site=site,
                            metric=metric,
                            physical_admitted=row["physical_admitted"],
                            before=before,
                            after=after,
                            common=common,
                            before_base_status=None if control == "zero" else old["base_status"],
                            after_base_status=row["base_status"],
                            before_minus_status=None if control == "zero" else old["minus_status"],
                            after_minus_status=row["minus_status"],
                            before_plus_status=None if control == "zero" else old["plus_status"],
                            after_plus_status=row["plus_status"],
                            difference=after - before if common else None,
                            improved=after < before if common else None,
                            worsened=after > before if common else None,
                        )
                    )
    return output


def pair_summary(rows):
    output = []
    for key, group in paired.group_rows(rows, PAIR_KEYS).items():
        planned, required = slots(key[0], group)
        common = [r for r in group if r["common"]]
        improved = sum(r["improved"] for r in common)
        worsened = sum(r["worsened"] for r in common)
        row = dict(
            **paired.group_header(key, PAIR_KEYS),
            candidate=group[0]["candidate"],
            reference=group[0]["reference"],
            planned=planned,
            required=required,
            common=len(common),
            improved=improved,
            worsened=worsened,
            tied=len(common) - improved - worsened,
        )
        for metric in ("before", "after"):
            row.update(paired.statistics(group, metric, metric + "_all"))
            row.update(paired.statistics(common, metric, metric + "_common"))
        row.update(paired.statistics(common, "difference", "difference"))
        row["mean_lower"] = bool(common and row["after_common_mean"] < row["before_common_mean"])
        row["primary"] = (
            key[0] == "training" and key[3] == "signed" and key[4] == "full6" and row["reference"] != "zero"
        )
        row["passed"] = len(common) == required and improved >= 20 and row["mean_lower"] if row["primary"] else None
        output.append(row)
    return output


def gates(pairs):
    primary = [r for r in pairs if r["primary"]]
    expected = {(f"{a}_vs_{b}", seed) for a, b in COMPARISONS for seed in probe.SEEDS}
    groups = paired.group_rows(primary, ("comparison", "seed"))
    verify(set(groups) == expected, "B24b complete primary comparison and seeds")
    gate = []
    for key, rows in groups.items():
        by_metric = {r["metric"]: r for r in rows}
        verify(len(rows) == len(METRICS) and set(by_metric) == set(METRICS), "B24b four primary metrics")
        row = dict(
            **paired.group_header(key, ("comparison", "seed")),
            group="training",
            backend="signed",
            period="full6",
            required=38,
            minimum_improved=20,
        )
        for metric, score in by_metric.items():
            row.update({f"{metric}_{k}": score[k] for k in ("common", "improved", "mean_lower", "passed")})
        row["passed"] = all(r["passed"] for r in rows)
        gate.append(row)
    stable = []
    for key, rows in paired.group_rows(gate, ("comparison",)).items():
        verify({r["seed"] for r in rows} == set(probe.SEEDS), "B24b distinct primary seeds")
        stable.append(
            dict(
                comparison=key[0],
                signed_seeds_passed=sum(r["passed"] for r in rows),
                stable=all(r["passed"] for r in rows),
            )
        )
    return gate, stable


def summaries(rows):
    output = []
    for key, group in paired.group_rows(rows, KEYS).items():
        planned, required = slots(key[0], group)
        row = dict(**paired.group_header(key, KEYS), planned=planned, required=required)
        for metric in (*METRICS, "zero_response_mae"):
            row.update(paired.statistics(group, metric, metric))
        output.append(row)
    return output


def run(args):
    start, wall = process_time(), perf_counter()
    verify(args.output.resolve() == report_path(args.root).resolve() and not args.output.exists(), "B24b fresh report")
    proc, ident, worktree = direction.b16.environment(args)
    context = direction.load_inputs(args.root, ident)
    context["data"].cache_size = 1
    source = source_ids()
    originals, baselines, keys, records, evidence = {}, {}, {}, {}, {}
    for seed in probe.SEEDS:
        originals[seed], baselines[seed], keys[seed] = probe.original(args.root, ident, seed)
        probe.check_groups(originals[seed]["groups"], context)
        evidence[f"joint/{seed}"] = dict(
            canopy=keys[seed], original=originals[seed]["original"], fit=originals[seed]["candidate"]
        )
        for name in probe.NAMES:
            records[name, seed], evidence[f"{name}/{seed}"] = load_model(
                args.root, context, originals[seed], baselines[seed], ident, name, seed, keys[seed]
            )
    groups = originals[probe.SEEDS[0]]["groups"]
    physical, models, attempts = collect(args.root, context, originals, baselines, records, groups)
    arms, rows = metric_rows(physical, models, groups, attempts)
    pair_rows = pair_sites(rows)
    pair_groups = pair_summary(pair_rows)
    gate, stable = gates(pair_groups)
    tables = dict(
        ARMS=arms,
        STATIONS=rows,
        SUMMARY=summaries(rows),
        PAIR_SITES=pair_rows,
        PAIR_SUMMARY=pair_groups,
        GATES=gate,
        STABLE=stable,
        ATTEMPTS=attempts,
        FAILURES=[r for r in attempts if r["status"] != "ok"],
    )
    for seed in probe.SEEDS:
        verify(probe.original(args.root, ident, seed)[2] == keys[seed], "B24b B24a source changed")
        for name in probe.NAMES:
            proof = evidence[f"{name}/{seed}"]
            path, fit = Path(proof["folder"]), Path(proof["fit_path"])
            verify(
                digest(path / "run.json") == proof["report"]
                and digest(path / "complete.json") == proof["receipt"]
                and digest(fit / "run.json") == proof["fit"]["report"]
                and digest(fit / "complete.json") == proof["fit_receipt"]
                and digest(fit / proof["weight"]) == proof["fit"]["weights"],
                "B24b source or weight changed",
            )
    verify(
        direction.load_inputs(args.root, ident)["proof"] == context["proof"] and source_ids() == source,
        "B24b input or evaluator source changed",
    )
    args.output.mkdir(parents=True, exist_ok=False)
    files = {k: annual.save(args.output / f"BRIDGE_LEAF_PROBE_{k}.tsv", v) for k, v in tables.items()}
    record = dict(
        **identity(args),
        runtime=ident,
        worktree=worktree,
        protocol=probe.protocol_digest(),
        source=source,
        groups=groups,
        inputs=context["proof"],
        evidence=evidence,
        files=files,
        stable=stable,
        physical={
            s: None if v is None else {a: {k: array_sha(x) for k, x in d.items()} for a, d in v.items()}
            for s, v in physical.items()
        },
        cpu_s=process_time() - start,
        wall_s=perf_counter() - wall,
        peak_mib=proc.memory_info().peak_wset / 2**20,
        peak_private_mib=proc.memory_info().peak_pagefile / 2**20,
    )
    write(args.output / "run.json", record)
    verify(
        all(digest(args.output / f"BRIDGE_LEAF_PROBE_{k}.tsv") == v["sha"] for k, v in files.items()),
        "B24b table seals",
    )
    write(args.output / "complete.json", dict(run=digest(args.output / "run.json")))
    return record


if __name__ == "__main__":
    run(cli)
