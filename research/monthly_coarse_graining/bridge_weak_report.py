"""B16 independent readback, station-equal directional comparisons and completeness gates."""

import argparse
import csv
import os
from pathlib import Path
from time import perf_counter, process_time


def options(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "cache", "output"):
        cli.add_argument("--" + name, type=Path, required=True)
    cli.add_argument("--cpu", type=int, required=True)
    cli.add_argument("--without-expand", action="store_true")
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

from . import bridge_weak as forecast
from . import bridge_weak_readback as readback
from . import independent_response as independent
from . import scale_base_weak
from . import weak_directions as weak
from . import weak_directions_compare as comparison
from .compact_audit import read_json
from .compact_run import OBS
from .delivery_capture import sha, verify
from .fit_horizon import write
from .fit_water import identity, scripts
from .spatial_evidence import close, digest

MAIN = "weighted_half_contrast_l2_error"
METRICS = (MAIN, "physical_norm", "forecast_norm", "relative_l2", "norm_ratio", "cosine")
DIRECTION_KEYS = ("kind", "seed", "backend", "window", "direction")
PAIR_KEYS = ("comparison", "seed", "backend", "window", "direction")
PLANNED, ELIGIBLE = 8, 7


def kinds(without_expand):
    return forecast.KINDS[:-1] if without_expand else forecast.KINDS


def report_path(root, without_expand):
    return Path(root) / forecast.BASE / ("early" if without_expand else "report")


def source_ids(selected):
    source = scripts(("bridge_weak_report", "bridge_weak_readback", "window_review", "weak_directions_compare"))
    for kind in selected:
        source |= forecast.source_ids(kind)
    return source


def zero_error(physical_norm, direction):
    """A zero forecast's weighted half-contrast error, using the original perturbation step."""
    return physical_norm * independent.PAIRS[direction][2] if physical_norm is not None else None


def metric_rows(model, physical):
    """One planned station row per direction and one row for each carbon channel."""
    directions, channels, attempts = [], [], []
    for site, item in model["sites"].items():
        eligible = item["status"] == "physically_admitted"
        reason = None if eligible else item["reason"]
        for backend in weak.BACKENDS:
            header = dict(
                kind=model["kind"], seed=model["seed"], backend=backend, site=site, physical_admitted=eligible
            )
            for arm in independent.ARM_NAMES:
                attempt = item["arms"][arm][backend] if eligible else {}
                parity = item["arms"][arm]["comparison"] if eligible else {}
                attempts.append(
                    dict(
                        **header,
                        arm=arm,
                        status=attempt.get("status", item["status"]),
                        reason=attempt.get("reason", reason),
                        daily=attempt.get("daily"),
                        final=attempt.get("final"),
                        negative_days=len(attempt["negative"]) if "negative" in attempt else None,
                        last_clock=attempt.get("last_clock"),
                        overlap_status=parity.get("status"),
                        overlap_passed=parity.get("passed"),
                        overlap_max_abs=parity.get("max_abs"),
                    )
                )
            for window in independent.WINDOWS:
                for axis, (minus, plus, h) in independent.PAIRS.items():
                    keys = dict(**header, window=window, direction=axis)
                    if eligible:
                        endpoints = {arm: item["arms"][arm][backend]["status"] for arm in ("base", minus, plus)}
                        central = item[backend]["central"][window].get(axis)
                        measured = central is not None
                        verify(measured == all(endpoints[arm] == "ok" for arm in (minus, plus)), "B16 endpoint status")
                        ref = physical[site]["central"][window][axis]["physical_norm"]
                        if measured:
                            verify(
                                close(central["physical_norm"], ref)
                                and close(central[MAIN], h * central["weighted_l2_error"]),
                                "B16 secant and half-contrast identity",
                            )
                        status = "ok" if measured else "model_failed"
                        why = (
                            "; ".join(
                                item["arms"][arm][backend]["reason"] for arm in (minus, plus) if endpoints[arm] != "ok"
                            )
                            or None
                        )
                    else:
                        endpoints = {}
                        central, ref, measured, status, why = None, None, False, item["status"], reason
                    values = {metric: central[metric] if central is not None else None for metric in METRICS}
                    values["physical_norm"] = ref
                    directions.append(
                        dict(
                            **keys,
                            status=status,
                            reason=why,
                            base_status=endpoints.get("base"),
                            minus_status=endpoints.get(minus),
                            plus_status=endpoints.get(plus),
                            minus_arm=minus,
                            plus_arm=plus,
                            step=h,
                            zero_error=zero_error(ref, axis),
                            **values,
                        )
                    )
                    for name in OBS:
                        target = physical[site]["channels"][window][axis][name] if eligible else {}
                        candidate = item[backend]["channels"][window][axis][name] if measured else {}
                        if measured:
                            verify(
                                candidate["informative"] == target["informative"]
                                and close(candidate["physical"], target["physical"])
                                and close(candidate["threshold"], target["threshold"]),
                                "B16 physical channel identity",
                            )
                        informative = target.get("informative")
                        response = candidate.get("forecast")
                        reversal = mismatch = no_change = None
                        if measured:
                            reversal = bool(informative and target["physical"] * response < 0)
                            mismatch = bool(informative and not candidate["same_direction"])
                            no_change = bool(informative and response == 0)
                        channels.append(
                            dict(
                                **keys,
                                channel=name,
                                status=status,
                                physical=target.get("physical"),
                                threshold=target.get("threshold"),
                                informative=informative,
                                forecast=response,
                                same_direction=candidate.get("same_direction"),
                                informative_reversal=reversal,
                                informative_mismatch=mismatch,
                                informative_zero=no_change,
                                **{
                                    k: candidate.get(k)
                                    for k in ("relative_l2", "norm_ratio", "cosine", "normalized_rmse")
                                },
                            )
                        )
    return directions, channels, attempts


def group_rows(rows, keys):
    groups = {}
    for row in rows:
        key = tuple(row[k] for k in keys)
        groups.setdefault(key, []).append(row)
    return groups


def group_header(key, fields):
    return dict(zip(fields, key, strict=True))


def slots(rows):
    verify(
        len(rows) == len({r["site"] for r in rows}) == PLANNED
        and sum(r["physical_admitted"] for r in rows) == ELIGIBLE,
        "B16 expected seven admitted and one failed physical station",
    )
    return dict(planned=PLANNED, physically_admitted=ELIGIBLE, inherited_physical_failures=PLANNED - ELIGIBLE)


def statistics(rows, metric, prefix):
    result = comparison.statistics({r["site"]: r[metric] for r in rows})
    return {f"{prefix}_{k}": v for k, v in result.items()}


def direction_summary(rows):
    output = []
    for key, group in group_rows(rows, DIRECTION_KEYS).items():
        counts = slots(group)
        measured = sum(r["status"] == "ok" for r in group)
        record = dict(
            **group_header(key, DIRECTION_KEYS),
            **counts,
            available=measured,
            model_failed=ELIGIBLE - measured,
        )
        for metric in (*METRICS, "zero_error"):
            record.update(statistics(group, metric, metric))
        output.append(record)
    return output


def channel_summary(rows):
    fields = (*DIRECTION_KEYS, "channel")
    output = []
    for key, group in group_rows(rows, fields).items():
        counts = slots(group)
        present = [r for r in group if r["status"] == "ok"]
        informative = [r for r in present if r["informative"]]
        output.append(
            dict(
                **group_header(key, fields),
                **counts,
                available=len(present),
                physical_informative=sum(r["informative"] is True for r in group),
                available_informative=len(informative),
                informative_correct=sum(r["same_direction"] for r in informative),
                informative_reversal=sum(r["informative_reversal"] for r in informative),
                informative_mismatch=sum(r["informative_mismatch"] for r in informative),
                informative_zero=sum(r["informative_zero"] for r in informative),
            )
        )
    return output


def comparisons(selected):
    return (
        tuple((kind, "historical") for kind in selected if kind != "historical")
        + (("joint", "grouped"),)
        + tuple((kind, "zero") for kind in selected)
    )


def pair_sites(rows, selected):
    """Preserve every planned slot in each actual same-seed comparison."""
    by_model = {key: {r["site"]: r for r in group} for key, group in group_rows(rows, DIRECTION_KEYS).items()}
    output = []
    for candidate, control in comparisons(selected):
        name = f"{candidate}_vs_{control}"
        for key, stations in by_model.items():
            kind, seed, backend, window, axis = key
            if kind != candidate:
                continue
            baseline = stations if control == "zero" else by_model[(control, seed, backend, window, axis)]
            verify(stations.keys() == baseline.keys(), "B16 paired roster")
            for site, row in stations.items():
                old = baseline[site]
                eligible = row["physical_admitted"]
                verify(
                    old["physical_admitted"] == eligible
                    and close(old["physical_norm"], row["physical_norm"])
                    and close(old["zero_error"], row["zero_error"]),
                    "B16 paired physical direction",
                )
                before = old["zero_error"] if control == "zero" else old[MAIN]
                after = row[MAIN]
                common = before is not None and after is not None
                output.append(
                    dict(
                        comparison=name,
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
    for key, group in group_rows(rows, PAIR_KEYS).items():
        counts = slots(group)
        common = [r for r in group if r["common"]]
        improved = sum(r["improved"] for r in common)
        worsened = sum(r["worsened"] for r in common)
        row = dict(
            **group_header(key, PAIR_KEYS),
            candidate=group[0]["candidate"],
            reference=group[0]["reference"],
            **counts,
            common=len(common),
            improved=improved,
            worsened=worsened,
            tied=len(common) - improved - worsened,
        )
        for metric in ("before_error", "after_error"):
            row.update(statistics(group, metric, metric + "_all"))
            row.update(statistics(common, metric, metric + "_common"))
        row.update(statistics(common, "difference", "difference"))
        row["passed"] = (
            len(common) == ELIGIBLE
            and row["after_error_common_mean"] < row["before_error_common_mean"]
            and improved >= 4
        )
        output.append(row)
    return output


def stable_summary(groups):
    output = []
    expected = {
        (seed, backend, window)
        for seed in forecast.SEEDS
        for backend in weak.BACKENDS
        for window in independent.WINDOWS
    }
    for key, rows in group_rows(groups, ("comparison", "direction")).items():
        verify(
            len(rows) == len(expected) and {(r["seed"], r["backend"], r["window"]) for r in rows} == expected,
            "B16 distinct two seeds, windows and entry points",
        )
        strict = sum(r["passed"] for r in rows if r["backend"] == "strict")
        signed = sum(r["passed"] for r in rows if r["backend"] == "signed")
        output.append(
            dict(
                **group_header(key, ("comparison", "direction")),
                candidate=rows[0]["candidate"],
                reference=rows[0]["reference"],
                expected_per_entry=len(forecast.SEEDS) * len(independent.WINDOWS),
                strict_groups_passed=strict,
                signed_groups_passed=signed,
                stable=strict == signed == len(forecast.SEEDS) * len(independent.WINDOWS),
            )
        )
    return output


def tables(directions, channels, attempts, selected):
    paired = pair_sites(directions, selected)
    pairs = pair_summary(paired)
    return dict(
        directions=directions,
        channels=channels,
        attempts=attempts,
        direction_summary=direction_summary(directions),
        channel_summary=channel_summary(channels),
        pair_sites=paired,
        pair_summary=pairs,
        stable=stable_summary(pairs),
    )


def save_tables(folder, data):
    hashes = {}
    for name, rows in data.items():
        verify(bool(rows), "B16 nonempty table: " + name)
        path = folder / f"BRIDGE_WEAK_{name.upper()}.tsv"
        with path.open("x", encoding="utf8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]), delimiter="\t", lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        hashes[path.name] = dict(sha256=digest(path), rows=len(rows))
    return hashes


def run(args):
    wall, cpu = perf_counter(), process_time()
    verify(
        args.output.resolve() == report_path(args.root, args.without_expand).resolve() and not args.output.exists(),
        "registered fresh B16 report directory",
    )
    proc, ident, worktree = forecast.environment(args)
    selected = kinds(args.without_expand)
    sources = source_ids(selected)
    plan = forecast.protocol_digest()
    inputs = scale_base_weak.inputs(args.root)
    direction_rows, channel_rows, attempt_rows = [], [], []
    evidence, baseline, physical_baseline = {}, None, None
    for kind in selected:
        evidence[kind] = {}
        for seed in forecast.SEEDS:
            record, receipt, physical = readback.read_model(args.root, inputs, ident, kind, seed)
            if baseline is None:
                baseline, physical_baseline = record, physical
            else:
                readback.common_identity(baseline, record)
                verify(close(physical, physical_baseline), "B16 raw physical observations or directions changed")
            if kind != "historical":
                old = evidence["historical"][str(seed)]["fit"]
                verify(
                    record["training"]["historical"] == {k: old[k] for k in ("report", "weights")}, "B16 historical fit"
                )
            fit = record["training"]["fit"]
            fit_path = Path(record["fit_path"])
            ck_file = read_json(fit_path / "run.json")["checkpoints"][str(fit["step"])]["file"]
            evidence[kind][str(seed)] = dict(
                **receipt,
                fit=fit,
                fit_path=str(fit_path),
                weight_file=ck_file,
                fit_receipt=record["training"]["receipt"],
                source=record["source"],
                work={k: record[k] for k in ("cpu_s", "wall_s", "peak_mib")},
                summary=record["summary"],
            )
            d, c, a = metric_rows(record, physical)
            direction_rows.extend(d)
            channel_rows.extend(c)
            attempt_rows.extend(a)
    result = tables(direction_rows, channel_rows, attempt_rows, selected)
    for kind, models in evidence.items():
        for seed, item in models.items():
            folder = forecast.forecast_path(args.root, kind, int(seed))
            fit = Path(item["fit_path"])
            verify(
                digest(folder / "run.json") == item["run"]
                and digest(folder / "complete.json") == item["receipt"]
                and digest(fit / "run.json") == item["fit"]["report"]
                and digest(fit / "complete.json") == item["fit_receipt"]
                and digest(fit / item["weight_file"]) == item["fit"]["weights"],
                "B16 input forecast or training seal changed",
            )
    verify(
        scale_base_weak.inputs(args.root)[2:] == inputs[2:]
        and source_ids(selected) == sources
        and forecast.protocol_digest() == plan,
        "B16 report input or source changed",
    )
    args.output.mkdir(parents=True, exist_ok=False)
    table_seals = save_tables(args.output, result)
    record = dict(
        **identity(args),
        format=1,
        group="train",
        kinds=list(selected),
        seeds=list(forecast.SEEDS),
        runtime=ident,
        worktree=worktree,
        source=sources,
        plan=plan,
        weak_plan=sha(weak.PLAN.read_bytes()),
        roster=inputs[2],
        directions=inputs[4],
        inputs=evidence,
        physical=physical_baseline,
        metric=MAIN,
        table_seals=table_seals,
        cpu_s=process_time() - cpu,
        wall_s=perf_counter() - wall,
        peak_mib=proc.memory_info().peak_wset / 2**20,
    )
    write(args.output / "run.json", record)
    write(args.output / "complete.json", dict(run=digest(args.output / "run.json"), tables=table_seals, group="train"))
    return record


if __name__ == "__main__":
    run(cli)
