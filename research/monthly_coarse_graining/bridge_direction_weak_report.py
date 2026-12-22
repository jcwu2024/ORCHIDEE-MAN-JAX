"""Independent B18 directory readback and three-group directional comparisons."""

import argparse
import csv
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

import numpy as np

from . import bridge_direction_weak as forecast
from . import bridge_weak as b16
from . import bridge_weak_report as paired
from . import compact_package as package
from . import independent_response as independent
from . import weak_directions as weak
from . import window_review
from .compact_audit import read_json
from .compact_run import OBS, PARAMS
from .confirm_inputs import worktree_identity
from .delivery_capture import sha, verify
from .fit_horizon import write
from .fit_water import identity, scripts
from .spatial_evidence import close, digest

KEYS = ("group", "kind", "seed", "backend", "window", "direction")
PAIR_KEYS = ("group", "comparison", "seed", "backend", "window", "direction")
METRICS = paired.METRICS
MAIN = forecast.MAIN
COMPARISONS = (("rotate", "joint"), ("rotate", "zero"), ("joint", "zero"))


def report_path(root):
    return Path(root) / forecast.BASE / "weak/report"


def source_ids():
    return (
        forecast.source_ids("joint")
        | forecast.source_ids("rotate")
        | scripts(("bridge_direction_weak_report", "bridge_weak_report", "weak_directions_compare", "window_review"))
    )


def load_model(root, context, ident, kind, seed):
    folder = forecast.forecast_path(root, kind, seed)
    record, run_digest = weak.complete_report(folder)
    receipt = read_json(folder / "complete.json")
    verify(
        receipt == forecast.seal(kind, seed, run_digest)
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
        and record["arms"] == list(forecast.ARMS),
        "B18 forecast receipt",
    )
    forecast.check_scope(record, context)
    fit, meta, proof, strict, signed = forecast.fit_identity(root, context, ident, record["physics"], kind, seed)
    verify(
        Path(record["fit_path"]).resolve() == fit
        and record["training"] == proof
        and record["candidate"] == strict
        and record["signed_candidate"] == signed
        and record["summary"] == forecast.summary(record),
        "B18 checkpoint and forecast completeness",
    )
    evidence = dict(
        path=str(folder.resolve()),
        run=run_digest,
        receipt=digest(folder / "complete.json"),
        fit_path=str(fit),
        fit=proof["fit"],
        fit_receipt=proof["receipt"],
        weight_file=meta["checkpoints"]["232"]["file"],
        source=record["source"],
        summary=record["summary"],
        work={key: record[key] for key in ("cpu_s", "wall_s", "peak_mib")},
    )
    return record, evidence


def read_site(folder, case, actual, item):
    """Independently verify each success, failure, overlap, saved observation and score."""
    predicted = {b: {} for b in forecast.BACKENDS}
    files = {b: set() for b in forecast.BACKENDS}
    for arm, entry in item["arms"].items():
        verify(set(entry) == set(forecast.BACKENDS) | {"comparison"}, "B18 entry points and overlap")
        outcomes = {}
        for backend in forecast.BACKENDS:
            outcomes[backend] = daily, final, _ = window_review.prediction(
                folder / backend, arm, entry[backend], case, backend
            )
            if daily is None:
                continue
            verify(daily["obs"].shape == (2190, 6) and int(final["column.clock"]) == 140160, "B18 six-year clock")
            files[backend].update((f"{arm}.npz", f"{arm}-end.npz"))
            predicted[backend][arm] = daily["obs"]
        verify(close(weak.overlap(**outcomes), entry["comparison"]), "B18 strict/signed overlap")
    for backend in forecast.BACKENDS:
        verify(
            {p.name for p in (folder / backend).iterdir()} == files[backend],
            "B18 success/failure archive inventory",
        )
        saved = item[backend]
        scored, arrays = forecast.metrics(actual, predicted[backend])
        previous = package.read_npz(folder / f"{backend}-response.npz", saved["archive"])
        verify(set(previous) == set(arrays), "B18 response archive fields")
        for key, field in arrays.items():
            np.testing.assert_array_equal(previous[key], field)
        verify(close(scored, {k: v for k, v in saved.items() if k != "archive"}), "B18 raw metric readback")


def read_models(root, context, records):
    """Read physical arrays once per station, with every model verified against those same values."""
    physical = {}
    for group, sites in context["groups"].items():
        for site in sites:
            if forecast.admitted_status(context, group, site) != "physically_admitted":
                continue
            case = forecast.case_for(context, group, site)
            actual, configs, proof = forecast.read_labels(root, context, group, site, case)
            baseline, _ = forecast.metrics(actual, actual)
            physical[site] = dict(
                arrays={arm: sha(a.tobytes()) for arm, a in actual.items()},
                physical_norm=baseline["physical_norm"],
                channels=baseline["channels"],
            )
            for (kind, seed), record in records.items():
                site_record = record["sites"][site]
                verify(
                    site_record["case"] == case.origin["case"]
                    and site_record["initial"] == case.origin["initial"]
                    and site_record["forcing"] == case.origin["forcing"]
                    and site_record["configuration"] == configs
                    and site_record["reference"] == proof,
                    "B18 common physical case, archive and intervention identities",
                )
                read_site(forecast.forecast_path(root, kind, seed) / site, case, actual, site_record)
            print(group, site, "read back", flush=True)
    return physical


def metric_rows(model, physical):
    directions, channels, attempts = [], [], []
    for site, item in model["sites"].items():
        eligible = item["status"] == "physically_admitted"
        reason = None if eligible else item["reason"]
        for backend in forecast.BACKENDS:
            key = dict(
                group=item["group"],
                kind=model["kind"],
                seed=model["seed"],
                backend=backend,
                site=site,
                physical_admitted=eligible,
            )
            for arm in forecast.ARMS:
                attempt = item["arms"][arm][backend] if eligible else {}
                parity = item["arms"][arm]["comparison"] if eligible else {}
                attempts.append(
                    dict(
                        **key,
                        arm=arm,
                        status=attempt.get("status", item["status"]),
                        reason=attempt.get("reason", reason),
                        daily=attempt.get("daily"),
                        final=attempt.get("final"),
                        last_clock=attempt.get("last_clock"),
                        negative_days=len(attempt["negative"]) if "negative" in attempt else None,
                        overlap_status=parity.get("status"),
                        overlap_passed=parity.get("passed"),
                        overlap_max_abs=parity.get("max_abs"),
                    )
                )
            for window in independent.WINDOWS:
                for axis, (minus, plus, h) in forecast.PAIRS.items():
                    header = dict(**key, window=window, direction=axis)
                    if eligible:
                        endpoints = {arm: item["arms"][arm][backend]["status"] for arm in ("base", minus, plus)}
                        center = item[backend]["central"][window].get(axis)
                        ref = physical[site]["physical_norm"][window][axis]
                        verify(
                            (center is not None) == all(endpoints[arm] == "ok" for arm in (minus, plus))
                            and close(item[backend]["physical_norm"][window][axis], ref),
                            "B18 endpoint status and physical response size",
                        )
                        if center is not None:
                            verify(
                                close(center["physical_norm"], ref)
                                and close(center[MAIN], h * center["weighted_l2_error"]),
                                "B18 weighted half-contrast",
                            )
                        why = (
                            " / ".join(
                                item["arms"][arm][backend]["reason"] for arm in (minus, plus) if endpoints[arm] != "ok"
                            )
                            or None
                        )
                        status = "ok" if center is not None else "model_failed"
                    else:
                        center, ref, endpoints, why, status = None, None, {}, reason, item["status"]
                    values = {metric: center[metric] if center is not None else None for metric in METRICS}
                    values["physical_norm"] = ref
                    directions.append(
                        dict(
                            **header,
                            status=status,
                            reason=why,
                            base_status=endpoints.get("base"),
                            minus_arm=minus,
                            plus_arm=plus,
                            minus_status=endpoints.get(minus),
                            plus_status=endpoints.get(plus),
                            step=h,
                            zero_error=paired.zero_error(ref, axis),
                            **values,
                        )
                    )
                    for channel in OBS:
                        target = physical[site]["channels"][window][axis][channel] if eligible else {}
                        pred = item[backend]["channels"][window][axis][channel] if center is not None else {}
                        if pred:
                            verify(
                                pred["informative"] == target["informative"]
                                and close(pred["physical"], target["physical"]),
                                "B18 physical channel response",
                            )
                        channels.append(
                            dict(
                                **header,
                                channel=channel,
                                status=status,
                                physical=target.get("physical"),
                                forecast=pred.get("forecast"),
                                informative=target.get("informative"),
                                same_direction=pred.get("same_direction"),
                                informative_reversal=bool(
                                    target["informative"] and target["physical"] * pred["forecast"] < 0
                                )
                                if pred
                                else None,
                                **{k: pred.get(k) for k in ("relative_l2", "norm_ratio", "cosine", "normalized_rmse")},
                            )
                        )
    return directions, channels, attempts


def slots(group, rows):
    planned, required = forecast.GROUPS[group], forecast.REQUIRED[group]
    n = sum(r["physical_admitted"] for r in rows)
    verify(
        len(rows) == len({r["site"] for r in rows}) == planned
        and (n == required if group == "legacy" else n <= planned),
        "B18 planned and physically admitted group denominator",
    )
    return dict(planned=planned, required=required, physically_admitted=n, physical_failed=planned - n)


def direction_summary(rows):
    output = []
    for key, group in paired.group_rows(rows, KEYS).items():
        row = dict(**paired.group_header(key, KEYS), **slots(key[0], group))
        row["available"] = sum(r["status"] == "ok" for r in group)
        row["model_failed"] = row["physically_admitted"] - row["available"]
        for metric in (*METRICS, "zero_error"):
            row.update(paired.statistics(group, metric, metric))
        output.append(row)
    return output


def pair_sites(rows):
    by_model = {key: {r["site"]: r for r in rs} for key, rs in paired.group_rows(rows, KEYS).items()}
    output = []
    for candidate, control in COMPARISONS:
        for key, stations in by_model.items():
            group, kind, seed, backend, window, axis = key
            if kind != candidate:
                continue
            baseline = stations if control == "zero" else by_model[(group, control, seed, backend, window, axis)]
            verify(stations.keys() == baseline.keys(), "B18 same-group, same-seed comparison")
            for site, row in stations.items():
                old = baseline[site]
                eligible = row["physical_admitted"]
                verify(
                    old["physical_admitted"] == eligible
                    and close(old["physical_norm"], row["physical_norm"])
                    and close(old["zero_error"], row["zero_error"]),
                    "B18 paired physical identity",
                )
                before = old["zero_error"] if control == "zero" else old[MAIN]
                after = row[MAIN]
                common = before is not None and after is not None
                output.append(
                    dict(
                        group=group,
                        comparison=f"{candidate}_vs_{control}",
                        candidate=candidate,
                        reference=control,
                        seed=seed,
                        backend=backend,
                        window=window,
                        direction=axis,
                        site=site,
                        physical_admitted=eligible,
                        before_status="ok" if control == "zero" and eligible else old["status"],
                        after_status=row["status"],
                        before_reason=None if control == "zero" and eligible else old["reason"],
                        after_reason=row["reason"],
                        before_error=before,
                        after_error=after,
                        common=common,
                        difference=after - before if common else None,
                        improved=after < before if common else None,
                        worsened=after > before if common else None,
                    )
                )
    return output


def pair_summary(rows):
    output = []
    for key, group in paired.group_rows(rows, PAIR_KEYS).items():
        counts = slots(key[0], group)
        common = [r for r in group if r["common"]]
        improved = sum(r["improved"] for r in common)
        worsened = sum(r["worsened"] for r in common)
        row = dict(
            **paired.group_header(key, PAIR_KEYS),
            **counts,
            candidate=group[0]["candidate"],
            reference=group[0]["reference"],
            common=len(common),
            improved=improved,
            worsened=worsened,
            tied=len(common) - improved - worsened,
            minimum_improved=counts["required"] // 2 + 1,
        )
        for metric in ("before_error", "after_error"):
            row.update(paired.statistics(group, metric, metric + "_all"))
            row.update(paired.statistics(common, metric, metric + "_common"))
        row.update(paired.statistics(common, "difference", "difference"))
        row["passed"] = (
            len(common) == counts["required"]
            and row["after_error_common_mean"] < row["before_error_common_mean"]
            and improved >= row["minimum_improved"]
        )
        output.append(row)
    return output


def stable_summary(rows):
    output = []
    fields = ("group", "comparison", "direction")
    expected = {(s, b, w) for s in forecast.SEEDS for b in forecast.BACKENDS for w in independent.WINDOWS}
    groups = paired.group_rows(rows, fields)
    verify(
        set(groups) == {(g, f"{a}_vs_{b}", d) for g in forecast.GROUPS for a, b in COMPARISONS for d in forecast.PAIRS},
        "B18 complete distinct comparison and group grid",
    )
    for key, group in groups.items():
        verify(
            len(group) == len(expected) and {(r["seed"], r["backend"], r["window"]) for r in group} == expected,
            "B18 separate seeds, windows and entries",
        )
        strict = sum(r["passed"] for r in group if r["backend"] == "strict")
        signed = sum(r["passed"] for r in group if r["backend"] == "signed")
        output.append(
            dict(
                **paired.group_header(key, fields),
                candidate=group[0]["candidate"],
                reference=group[0]["reference"],
                required=forecast.REQUIRED[key[0]],
                expected_per_entry=4,
                strict_groups_passed=strict,
                signed_groups_passed=signed,
                stable=strict == signed == 4,
            )
        )
    return output


def tables(records, physical):
    directions, channels, attempts = [], [], []
    for record in records.values():
        d, c, a = metric_rows(record, physical)
        directions.extend(d)
        channels.extend(c)
        attempts.extend(a)
    pairs = pair_sites(directions)
    summary = pair_summary(pairs)
    return dict(
        directions=directions,
        channels=channels,
        attempts=attempts,
        direction_summary=direction_summary(directions),
        pair_sites=pairs,
        pair_summary=summary,
        stable=stable_summary(summary),
    )


def save_tables(folder, data):
    seals = {}
    for name, rows in data.items():
        verify(bool(rows), "B18 nonempty table " + name)
        path = folder / f"BRIDGE_DIRECTION_WEAK_{name.upper()}.tsv"
        with path.open("x", encoding="utf8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]), delimiter="\t", lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        seals[path.name] = dict(rows=len(rows), sha256=digest(path))
    return seals


def run(args):
    wall, cpu = perf_counter(), process_time()
    verify(args.output.resolve() == report_path(args.root).resolve() and not args.output.exists(), "B18 fresh report")
    proc, ident, worktree = b16.environment(args)
    context = forecast.load_inputs(args.root, ident)
    source = source_ids()
    records, evidence = {}, {}
    for kind in forecast.KINDS:
        evidence[kind] = {}
        for seed in forecast.SEEDS:
            record, item = load_model(args.root, context, ident, kind, seed)
            records[kind, seed] = record
            evidence[kind][str(seed)] = item
            if kind == "rotate":
                old = records["joint", seed]
                verify(
                    record["training"]["joint"] == old["training"]["fit"]
                    and record["training"]["roster"] == old["training"]["roster"]
                    and record["training"]["starting"] == old["training"]["starting"],
                    "B18 same-seed B10 comparison",
                )
    physical = read_models(args.root, context, records)
    data = tables(records, physical)
    for models in evidence.values():
        for item in models.values():
            folder, fit = Path(item["path"]), Path(item["fit_path"])
            verify(
                digest(folder / "run.json") == item["run"]
                and digest(folder / "complete.json") == item["receipt"]
                and digest(fit / "run.json") == item["fit"]["report"]
                and digest(fit / "complete.json") == item["fit_receipt"]
                and digest(fit / item["weight_file"]) == item["fit"]["weights"],
                "B18 input forecast or fit seal changed",
            )
    final = forecast.load_inputs(args.root, ident)
    verify(
        final["proof"] == context["proof"] and final["groups"] == context["groups"] and source_ids() == source,
        "B18 reference, selection or source changed",
    )
    args.output.mkdir(parents=True, exist_ok=False)
    seals = save_tables(args.output, data)
    record = dict(
        **identity(args),
        format=1,
        group="train",
        plan=forecast.protocol_digest(),
        runtime=ident,
        worktree=worktree,
        source=source,
        groups=context["groups"],
        inputs=context["proof"],
        evidence=evidence,
        physical=physical,
        seeds=list(forecast.SEEDS),
        kinds=list(forecast.KINDS),
        metric=MAIN,
        tables=seals,
        cpu_s=process_time() - cpu,
        wall_s=perf_counter() - wall,
        peak_mib=proc.memory_info().peak_wset / 2**20,
    )
    write(args.output / "run.json", record)
    write(args.output / "complete.json", dict(run=digest(args.output / "run.json"), tables=seals, group="train"))
    return record


if __name__ == "__main__":
    run(cli)
