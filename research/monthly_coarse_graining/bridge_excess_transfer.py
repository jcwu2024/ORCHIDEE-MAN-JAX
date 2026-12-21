"""B7c 固定开发站及原长期站预测。先验收 B7a/B7b 及同输入控制。"""

import argparse
import os
from pathlib import Path
from time import perf_counter, process_time

ENV = dict(
    PJRT_NPROC="1",
    JAX_ENABLE_X64="1",
    JAX_PLATFORMS="cpu",
    OPENBLAS_NUM_THREADS="1",
    OMP_NUM_THREADS="1",
    MKL_NUM_THREADS="1",
)


def options(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "cache", "output"):
        parser.add_argument("--" + k, type=Path, required=True)
    parser.add_argument("--kind", choices=("control", "validation", "long"), required=True)
    parser.add_argument("--seed", type=int, choices=(43, 71), required=True)
    parser.add_argument("--gate-sha", required=True)
    parser.add_argument("--cpu", type=int, required=True)
    return parser.parse_args(argv)


# ruff: noqa: E402
if __name__ == "__main__":
    import psutil

    cli = options()
    os.environ.update(ENV)
    psutil.Process().cpu_affinity([cli.cpu])

import csv

import jax
import numpy as np

from . import batch_assess as batch
from . import bridge_assess as assess
from . import bridge_excess_live as live
from . import bridge_excess_live_summary as live_summary
from . import bridge_excess_predict as predict
from . import capacity_assess as capacity
from . import scale_base_assess as cross
from . import seed_assess as seed_assess
from . import shared_score, signed_audit, spatial_evidence, weak_directions
from . import window_assess as dev
from . import window_long as long
from . import window_review as review
from .compact_audit import read_json, sha
from .compact_run import OBS
from .confirm_inputs import worktree_identity
from .delivery_capture import verify
from .fit_horizon import write
from .fit_water import identity, scripts
from .memory_inputs import runtime
from .rooted_boundary import load_fit

ROOT = assess.ROOT
BASE = assess.BRIDGE / "excess"
TRANSFER = BASE / "transfer"
PLAN = Path(__file__).with_name("BRIDGE_EXCESS_TRANSFER_PROTOCOL.md")
PLAN_SHA = "45cee4dc8bb72099ce45bfcdfd90e86807d599a2efd4f9e02b05c8f115a21c01"
LIVE = {
    43: "5da1b045ed5cb8e57d430ca634760a188e800956975001ed5c02979d10cc3db7",
    71: "e349e166c9f1bb7a652e4ce8dacc61f3b632e65e439ffd28baa61c70ab7cc63c",
}
CONTROL_SITE = live.trace.REFERENCE
CONTROL_VARIANTS = ("old", "disabled", "enabled")


def source_ids():
    names = (*live.SOURCES, *live_summary.SOURCES, "bridge_excess_predict", "bridge_excess_transfer", "bridge_assess")
    return batch.source_ids() | scripts(tuple(dict.fromkeys(names)))


def checked_gate(root, digest):
    """在开发或长期材料打开前，验证已明确批准的 B7b 独立读回。"""
    verify(sha(PLAN) == PLAN_SHA, "B7c registered protocol")
    folder = root / BASE / "live_summary"
    summary = read_json(folder / "run.json", digest)
    verify(
        read_json(folder / "complete.json") == dict(run=digest)
        and summary["passed"] is True
        and summary["source"] == scripts(live_summary.SOURCES)
        and summary["protocol"] == live.head.PROTOCOL
        and set(summary["inputs"]) == {"43", "71"}
        and set(summary["files"]) == {"ATTEMPTS", "SITES", "CONTROLS", "PAIRS"},
        "B7b independent readback gate",
    )
    pairs = []
    for name, receipt in summary["files"].items():
        path = folder / ("BRIDGE_EXCESS_B_" + name + ".tsv")
        verify(sha(path) == receipt["sha"], "changed B7b table")
        with path.open(encoding="utf8", newline="") as f:
            rows = list(csv.DictReader(f, delimiter="\t"))
        verify(len(rows) == receipt["count"], "B7b readback table count")
        if name == "PAIRS":
            for row in rows:
                if row["cohort"] == "all58" and row["seed"] != "both" and row["metric"] in ("A", "D"):
                    pairs.append(
                        dict(
                            row,
                            n=int(row["n"]),
                            expected=int(row["expected"]),
                            old_change=float(row["old_change"]),
                            old_lower=int(row["old_lower"]),
                        )
                    )
    verify(live_summary.decision(pairs), "B7b all58 A and D criterion")
    records = {}
    for s, expected in LIVE.items():
        record, actual = live.sealed(root / BASE / "live" / str(s), s)
        item = summary["inputs"][str(s)]
        verify(
            actual == expected == item["coupled"]
            and item["fixed"] == live.RECEIPTS[s]
            and record["head"]["parent"][str(s)]["report"] == live.RECEIPTS[s]
            and record["checkpoint"]["report"] == assess.CONTROL[s]["fit"]
            and record["checkpoint"]["weights"] == assess.CONTROL[s]["weights"],
            "different B7b live/head checkpoint",
        )
        records[s] = record
    return records, dict(
        summary=digest,
        receipt=sha(folder / "complete.json"),
        protocol=PLAN_SHA,
        live={str(k): v for k, v in LIVE.items()},
    )


def fit_inputs(root, seed, kind, ident, live_records):
    path = assess.historical_path(root, "fit", seed)
    meta, active, ck = assess.verified_fit(root, path, kind if kind != "control" else "validation", "control")
    backbone = dict(**ck, folder=path.relative_to(root).as_posix(), start=meta["starting"])
    parameters, head = live.candidate(root, seed, backbone, active)
    verify(
        meta["runtime"] == ident
        and backbone == live_records[seed]["checkpoint"]
        and head == live_records[seed]["head"]
        and sum(x.size for x in jax.tree.leaves(parameters)) == 1178,
        "B7c frozen backbone and coupled head",
    )
    p, norm, loaded = load_fit(path, ck["step"])
    verify(loaded == ck, "B7c historical weights")
    return path, meta, active, ck, p, norm, parameters, head


def data_021(root, seed, ident, live_record):
    """The one registered six-year training control, with archived B7b BASE receipt."""
    dataset = live.trace.inputs(root, ident)
    trace_path = root / assess.BRIDGE / "trace/extended" / str(seed)
    trace_record, digest = live.read.trace_receipt(trace_path, ident, dataset, "extended", seed, False)
    verify(digest == live_record["trace"], "B7c control trace origin")
    case, _, row, ticket = live.floor.b3_site(dataset, CONTROL_SITE, trace_path, trace_record)
    live_path = root / BASE / "live" / str(seed) / CONTROL_SITE
    saved = read_json(live_path / "site.json", live_record["receipts"][CONTROL_SITE])
    verify(
        saved["site"] == CONTROL_SITE
        and saved["case"] == row["case"]
        and saved["reference"] == row["arms"]
        and saved["report"] == row["report"]
        and saved["arms"]["base"]["parent"] == ticket["arms"]["base"]["sha"]
        and saved["arms"]["base"]["status"] == "ok",
        "B7b six-year control archive",
    )
    attempt = saved["arms"]["base"]
    np.testing.assert_array_equal(attempt["params"], case.params)
    archive = live.read.load_forecast(live_path / "base.npz", attempt, case)
    return (
        case,
        archive,
        attempt,
        dict(
            site=CONTROL_SITE,
            case=row["case"],
            b3=digest,
            b7b=live_record["receipts"][CONTROL_SITE],
            archive=attempt["sha"],
        ),
    )


def compare_attempts(old, recent):
    """Exact discrete checks, separately report the gs_sum diagnostic without waiving tolerance."""
    a, ae, ar = old
    b, be, br = recent
    if ar["status"] != br["status"]:
        return dict(passed=False, old_status=ar["status"], new_status=br["status"])
    if ar["status"] != "ok":
        return dict(passed=ar["reason"] == br["reason"], old_reason=ar["reason"], new_reason=br["reason"])
    daily, final = signed_audit.compare_fields(a, b), signed_audit.compare_fields(ae, be)
    maximum = max(*daily.values(), *final.values())
    core = max(*(v for k, v in daily.items() if k != "gs_sum"), *final.values())
    signs = bool(np.array_equal(np.sign(a["obs"]), np.sign(b["obs"])))
    return dict(
        passed=maximum <= signed_audit.ATOL and signs,
        max_abs=maximum,
        core_max_abs=core,
        gs_sum_max_abs=daily.get("gs_sum"),
        observation_signs=signs,
        daily=daily,
        final=final,
    )


def compare_archive(current, archive, arm):
    """B7b stores the common daily obs/clock, full end state and carbon audit."""
    daily, terminal, report = current
    verify(report["status"] == "ok", "coupled signed 021 control failed")
    daily_error = signed_audit.compare_fields(
        {k: archive[k] for k in ("obs", "clock")}, {k: daily[k] for k in ("obs", "clock")}
    )
    end_error = signed_audit.compare_fields({k: archive[k] for k in terminal}, terminal)
    maximum = max(*daily_error.values(), *end_error.values())
    signs = bool(np.array_equal(np.sign(archive["obs"]), np.sign(daily["obs"])))
    closure = spatial_evidence.close(arm["closure"], report["closure"])
    verify(
        report["zero_days"] == arm["zero_days"]
        and len(report["negative"]) == arm["negative_days"]
        and report["last_clock"] == arm["last_clock"],
        "coupled B7b daily diagnostics changed",
    )
    return dict(
        passed=maximum <= signed_audit.ATOL and signs and closure,
        max_abs=maximum,
        observation_signs=signs,
        closure=closure,
        daily=daily_error,
        final=end_error,
    )


def control_checks(attempts, archive, arm):
    compared = {b: compare_attempts(attempts["old"][b], attempts["disabled"][b]) for b in dev.BACKENDS}
    coupled = compare_archive(attempts["enabled"]["signed"], archive, arm)
    overlap = dev.compare(attempts["enabled"]["strict"], attempts["enabled"]["signed"])
    # A known strict physical failure is retained; two successful entries must pass the original overlap.
    passed = all(v["passed"] for v in compared.values()) and coupled["passed"]
    if overlap["status"] == "overlap":
        passed = passed and overlap["passed"]
    return dict(passed=passed, disabled=compared, coupled_archive=coupled, enabled_overlap=overlap)


def control_path(root, seed):
    return root / TRANSFER / "control" / str(seed)


def control_run(args, ident, proc, source, proof, records, inputs, ids, started):
    path, meta, _, ck, p, norm, parameters, head = inputs
    case, archive, arm, origin = data_021(args.root, args.seed, ident, records[args.seed])
    dest = args.output
    verify(dest.resolve() == control_path(args.root, args.seed).resolve(), "registered B7c control directory")
    dest.mkdir(parents=True, exist_ok=False)
    r = dict(
        **ids,
        kind="control",
        seed=args.seed,
        status="running",
        runtime=ident,
        source=source,
        gate=proof,
        fit=ck,
        head=head,
        origin=origin,
        attempts={},
        builds={},
    )
    result = {}
    old = seed_assess.predictors(path, meta, ck, r["builds"].setdefault("old", {}))
    new = predict.predictors(p, norm, parameters, r["builds"].setdefault("coupled", {}), enabled=False)
    for variant in CONTROL_VARIANTS:
        attempts = result[variant] = {}
        r["attempts"][variant] = {}
        for backend in dev.BACKENDS:
            runner = old[backend] if variant == "old" else new[backend]
            if variant != "old":
                runner.enabled = variant == "enabled"
            attempt = attempts[backend] = weak_directions.attempt(runner, case, case.params)
            folder = dest / variant / backend
            folder.mkdir(parents=True)
            weak_directions.persist(folder, "base", *attempt)
            r["attempts"][variant][backend] = attempt[2]
            r.update(
                cpu_s=process_time() - started[0],
                wall_s=perf_counter() - started[1],
                peak_mib=proc.memory_info().peak_wset / 2**20,
            )
            write(dest / "run.json", r)
            verify(r["peak_mib"] < 3072, "B7c control memory limit")
            print(args.seed, variant, backend, attempt[2]["status"], flush=True)
        if variant == "old":
            old = None
    r["comparison"] = control_checks(result, archive, arm)
    r["status"] = "complete" if r["comparison"]["passed"] else "control_failed"
    verify(source == source_ids(), "changed B7c control sources")
    write(dest / "run.json", r)
    verify(r["comparison"]["passed"], ("B7c control failed", r["comparison"]))
    write(dest / "complete.json", dict(run=sha(dest / "run.json")))
    return r


def read_control(root, seed, ident, proof, live_records, inputs):
    folder = control_path(root, seed)
    record, digest = weak_directions.complete_report(folder)
    ck, head = inputs[3], inputs[-1]
    verify(
        record["kind"] == "control"
        and record["status"] == "complete"
        and record["seed"] == seed
        and record["runtime"] == ident
        and record["source"] == source_ids()
        and record["gate"] == proof
        and record["fit"] == ck
        and record["head"] == head
        and read_json(folder / "complete.json") == dict(run=digest),
        "B7c control receipt",
    )
    case, archive, arm, origin = data_021(root, seed, ident, live_records[seed])
    verify(record["origin"] == origin, "B7c control case")
    attempts = {}
    for variant in CONTROL_VARIANTS:
        attempts[variant] = {
            backend: review.prediction(
                folder / variant / backend, "base", record["attempts"][variant][backend], case, backend
            )
            for backend in dev.BACKENDS
        }
    checked = control_checks(attempts, archive, arm)
    verify(checked["passed"] and spatial_evidence.close(checked, record["comparison"]), "B7c control readback")
    return record, digest


def assessment_record(args, ident, ids, source, proof, inputs, control_digest):
    path, meta, active, ck, _, _, _, head = inputs
    scoring = batch.protocol_digest()
    record = dict(
        **ids,
        format=1,
        kind=args.kind,
        variant="m48",
        seed=args.seed,
        task="expanded",
        mode="extended",
        objective="coupled",
        runtime=ident,
        environment={k: os.getenv(k) for k in ENV},
        source=source,
        protocol=scoring,
        transfer_protocol=PLAN_SHA,
        gate=proof,
        control=control_digest,
        fit=ck,
        fit_path=str(path.resolve()),
        head=head,
        group="validation" if args.kind == "validation" else "train",
        network=meta["network"],
        parameters=meta["parameters"],
        training_roster=meta["roster"],
        training_windows=meta["contract"]["years"],
        obs=list(OBS),
        sites={},
        builds={},
    )
    verify(record["physics"] == meta["physics"], "accepted B7c physical tree")
    return record


def forecast_run(args, ident, proc, source, proof, live_records, inputs, ids, started):
    control, digest = read_control(args.root, args.seed, ident, proof, live_records, inputs)
    verify(control["comparison"]["passed"], "B7c control gate")
    _, meta, active, _, p, norm, parameters, _ = inputs
    record = assessment_record(args, ident, ids, source, proof, inputs, digest)
    original = capacity.original_roster(args.root, meta, active, args.kind)
    panel = args.root / long.PANEL
    if args.kind == "validation":
        roster = assess.development_roster(panel, active)
        record.update(roster=roster, plan=record["protocol"], arms=list(dev.ARMS), historical={})
    else:
        old, new, manifests = long.frozen_references(args.root, original)
        record.update(
            roster=meta["roster"],
            reference_roster=original,
            physical=manifests,
            windows=long.WINDOWS,
            score_floor=shared_score.FLOOR,
        )
    forecasts = predict.predictors(p, norm, parameters, record["builds"])
    args.output.mkdir(parents=True, exist_ok=False)

    def persist():
        record.update(
            cpu_s=process_time() - started[0],
            wall_s=perf_counter() - started[1],
            peak_mib=proc.memory_info().peak_wset / 2**20,
        )
        write(args.output / "run.json", record)
        verify(record["peak_mib"] < 3072 and proc.cpu_affinity() == [args.cpu], "B7c assessment resource bound")

    persist()
    if args.kind == "validation":
        for row in roster["rows"]:
            site = row["site"]
            entry = cross.validation_site(panel, row, ident, record["physics"], forecasts, args.output / site)
            record["sites"][site] = entry
            persist()
            print(args.seed, site, entry["status"], *(entry[b]["status"] for b in dev.BACKENDS), flush=True)
        verify(assess.development_roster(panel, active) == roster, "changed development roster")
        summary = dev.summarize(record["sites"])
    else:
        for site in long.SITES:
            entry = cross.long_site(args.root, site, old, new, manifests, ident, forecasts, args.output / site)
            record["sites"][site] = entry
            persist()
            print(
                args.seed,
                site,
                entry["status"],
                {k: v["status"] for k, v in entry.get("backends", {}).items()},
                flush=True,
            )
        verify(long.frozen_references(args.root, original)[2] == manifests, "changed long reference receipts")
        summary = long.summarize(record["sites"])
    verify(capacity.original_roster(args.root, meta, active, args.kind) == original, "changed reference roster")
    verify(source == source_ids() and proof == checked_gate(args.root, args.gate_sha)[1], "changed B7c proof or source")
    record.update(status="complete", summary=summary)
    persist()
    write(args.output / "complete.json", capacity.seal(record, sha(args.output / "run.json")))
    return record


def readback(root, folder, ident, gate_sha):
    """Use the original raw-array validators for unchanged physical and observation gates."""
    verify(
        root.resolve() == ROOT.resolve() and folder.resolve().is_relative_to((root / TRANSFER).resolve()),
        "B7c readback root",
    )
    record, digest = weak_directions.complete_report(folder)
    kind, seed = record["kind"], record["seed"]
    verify(kind in ("validation", "long") and seed in LIVE, "B7c readback scope")
    live_records, proof = checked_gate(root, gate_sha)
    inputs = fit_inputs(root, seed, kind, ident, live_records)
    path, meta, active, ck, _, _, _, head = inputs
    control, control_digest = read_control(root, seed, ident, proof, live_records, inputs)
    verify(
        record["format"] == 1
        and record["group"] == ("validation" if kind == "validation" else "train")
        and record["status"] == "complete"
        and record["variant"] == "m48"
        and record["task"] == meta["task"]
        and record["mode"] == meta["mode"]
        and record["objective"] == "coupled"
        and record["runtime"] == ident
        and record["environment"] == ENV
        and record["source"] == source_ids()
        and record["protocol"] == batch.protocol_digest()
        and record["transfer_protocol"] == PLAN_SHA
        and record["gate"] == proof
        and record["control"] == control_digest
        and control["comparison"]["passed"]
        and record["fit"] == ck
        and record["head"] == head
        and record["network"] == meta["network"]
        and record["parameters"] == meta["parameters"]
        and record["training_roster"] == meta["roster"]
        and record["training_windows"] == meta["contract"]["years"]
        and record["physics"] == meta["physics"]
        and record["obs"] == list(OBS)
        and record["backend"] == "cpu"
        and record["precision"] == "float64"
        and Path(record["fit_path"]).resolve() == path.resolve()
        and read_json(folder / "complete.json") == capacity.seal(record, digest),
        "B7c assessment receipt",
    )
    original = capacity.original_roster(root, meta, active, kind)
    if kind == "validation":
        seed_assess.verify_development(record, assess.development_roster(root / long.PANEL, active), record["protocol"])
        n = review.check_validation(root, folder, record, ident, {})
    else:
        seed_assess.verify_long(record, meta, original)
        n = review.check_long(root, folder, record, ident)
    verify(sha(folder / "run.json") == digest, "changed B7c forecast receipt")
    return record, digest, n


def run(args):
    started = (process_time(), perf_counter())
    verify(args.root.resolve() == ROOT.resolve(), "fixed B7c physical root")
    verify(
        args.output.resolve().is_relative_to((args.root / TRANSFER).resolve()) and not args.output.exists(),
        "new B7c directory",
    )
    proc, ident = runtime(args)
    verify(proc.cpu_affinity() == [args.cpu] and all(os.getenv(k) == v for k, v in ENV.items()), "single CPU")
    worktree = worktree_identity()
    ids = dict(**identity(args), worktree=worktree)
    # First data prerequisite: no development or 48-year case read before this gate and same-input control.
    records, proof = checked_gate(args.root, args.gate_sha)
    inputs = fit_inputs(args.root, args.seed, args.kind, ident, records)
    source = source_ids()
    if args.kind == "control":
        return control_run(args, ident, proc, source, proof, records, inputs, ids, started)
    return forecast_run(args, ident, proc, source, proof, records, inputs, ids, started)


if __name__ == "__main__":
    run(cli)
