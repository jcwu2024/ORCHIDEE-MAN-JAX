"""C1 forward forecasts at the original, rank 17–32, and development sites."""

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
MODELS = {"m48x20": ("m48", 20), "m96x20": ("m96", 20), "m48x36": ("m48", 36), "m96x36": ("m96", 36)}
SEEDS = (43, 71)
KINDS = ("original", "extra", "validation")


def options(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "cache", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--name", choices=tuple(MODELS), required=True)
    parser.add_argument("--seed", type=int, choices=SEEDS, required=True)
    parser.add_argument("--kind", choices=KINDS, required=True)
    parser.add_argument("--cpu", type=int, required=True)
    return parser.parse_args(argv)


# ruff: noqa: E402
if __name__ == "__main__":
    import psutil

    cli = options()
    os.environ.update(ENV)
    psutil.Process().cpu_affinity([cli.cpu])

from . import batch_assess as batch
from . import bridge_assess as original
from . import bridge_expand_assess as expand
from . import bridge_expand_times as times
from . import capacity_assess as capacity
from . import scale_base_assess as cross
from . import seed_assess as evaluator
from . import shared_assess, shared_score, weak_directions
from . import window_assess as dev
from . import window_long as long
from .compact_audit import read_json, sha
from .compact_run import OBS
from .confirm_inputs import worktree_identity
from .delivery_capture import verify
from .fit_horizon import write
from .fit_water import identity, scripts
from .memory_inputs import runtime
from .spatial_evidence import close

ROOT = original.ROOT
BASE = original.BRIDGE / "scale"
STEPS = 1450
PLAN = Path(__file__).with_name("BRIDGE_SCALE_PROTOCOL.md")
PLAN_SHA = "b45f3b5878fd6e86c0dd72099d7213aeb06ddea7cf1bfbbe6856ef27000ae5cd"


def protocol_digest():
    digest = sha(PLAN)
    verify(digest == PLAN_SHA, "registered C1 protocol")
    return digest


def location(root, name, seed, kind):
    verify(name in MODELS and seed in SEEDS and kind in KINDS, "C1 evaluation scope")
    verify(name != "m48x20" or kind == "extra", "m48x20 already has the original and development predictions")
    return Path(root) / BASE / "eval" / name / str(seed) / kind


def source_ids(name, kind):
    sources = ["bridge_scale_eval"]
    if name != "m48x20":
        sources.append("bridge_scale_fit")
    if MODELS[name][1] == 36 or kind == "extra":
        sources.append("bridge_scale_data")
    return batch.source_ids() | times.source_ids("expand") | expand.source_ids() | scripts(sources)


def extra_proof(summary, digest):
    """Preserve all sixteen new ranks, including failed long-label admission."""
    rows = summary["rows"]
    admitted = {r["site"] for r in rows if r["status"] == "admitted"}
    verify(
        len(digest) == 64
        and all(c in "0123456789abcdef" for c in digest)
        and len(rows) == len({r["site"] for r in rows}) == summary["denominator"] == 16
        and [r["rank"] for r in rows] == list(range(17, 33))
        and len(admitted) == summary["counts"]["admitted"] >= 8
        and all(
            r["status"] in ("admitted", "physical_failed", "technical_failed")
            and type(r["physical_verified"]) is bool
            and (r["status"] != "admitted" or r["physical_verified"])
            for r in rows
        )
        and not set(r["site"] for r in rows) & set(long.SITES),
        "C1 complete nominal 17–32 physical and training slots",
    )
    return dict(
        report=digest,
        selection=summary["selection"],
        sites={
            r["site"]: dict(
                site=r["site"],
                rank=r["rank"],
                group="added"
                if r["status"] == "admitted"
                else "other_control"
                if r["physical_verified"]
                else "unavailable",
                teacher_status=r["status"],
                physical_verified=r["physical_verified"],
                row_sha=times.row_digest(r),
            )
            for r in rows
        },
    )


def accepted_extra(root):
    from . import bridge_scale_data

    summary, digest = bridge_scale_data.accepted(root, rehash=False)
    return extra_proof(summary, digest)


def model_scope(meta, active, ck, name, seed, ident, b15, extra):
    family, target = MODELS[name]
    contract = meta["contract"]
    years = contract["years"]
    long20 = set(long.MAIN) | set(b15["admitted"])
    expanded = set() if extra is None else {s for s, r in extra["sites"].items() if r["teacher_status"] == "admitted"}
    expected = long20 | expanded
    verify(
        meta["task"] == "expanded"
        and meta["mode"] == "extended"
        and meta["variant"] == family
        and meta["runtime"] == ident
        and meta["control"] is False
        and meta["completed"] == ck["step"] == contract["updates"] == STEPS
        and contract["seed"] == seed
        and meta["network"] == ck["network"] == evaluator.network(family, seed)
        and meta["parameters"] == evaluator.COUNTS[family]
        and meta["physics"] == long.long_panel.PHYSICS
        and meta["arms"] == list(weak_directions.FIT_ARMS)
        and meta["roster"]["group"] == "train"
        and len(meta["roster"]["rows"]) == len(active) == 58
        and active == {r["site"] for r in meta["roster"]["rows"] if r["status"] == "admitted"} == set(years)
        and len(long20) == 20
        and expected <= active
        and years == {s: 24 if s in expected else 6 for s in active}
        and (extra is None if target == 20 else extra is not None and 8 <= len(expanded) <= 16)
        and meta["starting"]["step"] == 2900
        and meta["rate"] == 0.00025
        and meta["epochs"] == 10
        and meta["batch"] == 2
        and contract["normalization_years"] == 6
        and contract["total_years"] == sum(years.values()) * len(meta["arms"]) * meta["epochs"]
        and contract["expansion"] == b15["report"],
        "C1 matched final architecture, roster and actual training exposure",
    )
    if name == "m48x20":
        verify(meta["objective"] == "expand" and contract["protocol"] == expand.protocol_digest(), "reuse B15 m48x20")
    else:
        verify(
            meta["name"] == name
            and meta["phase"] == "fit"
            and contract["protocol"] == protocol_digest()
            and contract["scale_teacher"] == (None if extra is None else extra["report"])
            and set(contract["added_sites"]) == expanded
            and contract["long_stations"] == len(expected),
            "C1 registered fit and exact new long-window exposure",
        )
    if extra is not None:
        verify(
            set(extra["sites"]) <= active and not set(extra["sites"]) & long20,
            "C1 new ranks distinct from old long sites",
        )


def load_model(root, name, seed, ident):
    """Accept an existing B15 M48 × 20 fit or one new C1 fit."""
    root = Path(root)
    verify(root.resolve() == ROOT.resolve() and name in MODELS and seed in SEEDS, "C1 model scope")
    if name == "m48x20":
        fit, meta, active, ck, _, b15 = expand.verified_fit(root, seed, "long")
    else:
        from . import bridge_scale_fit

        fit = bridge_scale_fit.folder(root, "fit", name, seed)
        meta = bridge_scale_fit.verify_fit(root, fit)
        active = {r["site"] for r in meta["roster"]["rows"] if r["status"] == "admitted"}
        ck = shared_assess.provenance(fit, STEPS, meta["roster"])
        b15 = expand.accepted(root)
    extra = accepted_extra(root) if MODELS[name][1] == 36 else None
    model_scope(meta, active, ck, name, seed, ident, b15, extra)
    verify(
        sha(fit / meta["checkpoints"][str(STEPS)]["file"]) == ck["weights"],
        "C1 final checkpoint weights",
    )
    return Path(fit).resolve(), meta, active, ck


def reference_context(root, kind, model):
    """The original ten-slot, frozen B15 sixteen-slot and new sixteen-slot records stay identifiable."""
    _, meta, active, _ = model
    if kind == "validation":
        roster = original.development_roster(root / long.PANEL, active)
        return dict(roster=roster, historical={}, arms=list(dev.ARMS)), tuple(r["site"] for r in roster["rows"]), roster
    if kind == "original":
        roster = capacity.original_roster(root, meta, active, "long")
        old, new, physical = long.frozen_references(root, roster)
        refs = times.references(root, rehash=False)
        verify(
            len(refs["sites"]) == 16 and set(refs["sites"]) <= active and set(refs["sites"]).isdisjoint(long.SITES),
            "C1 fixed separate B15 and B1 prediction sites",
        )
        fields = dict(
            roster=meta["roster"],
            reference_roster=roster,
            physical=physical,
            references=refs["seals"],
            transfer_roster=refs["sites"],
            windows=long.WINDOWS,
            score_floor=shared_score.FLOOR,
        )
        return fields, (*long.SITES, *refs["sites"]), (old, new, physical, refs)
    verify(kind == "extra", "C1 extra evaluation scope")
    extra = accepted_extra(root)
    existing = times.references(root, rehash=False)
    verify(
        set(extra["sites"]) <= active and set(extra["sites"]).isdisjoint((*long.SITES, *existing["sites"])),
        "C1 extra ranks outside original, transfer and B15 slots",
    )
    fields = dict(
        roster=meta["roster"],
        extra_roster=extra["sites"],
        references=dict(scale_reference=extra["report"], scale_selection=extra["selection"]),
        windows=long.WINDOWS,
        score_floor=shared_score.FLOOR,
    )
    return fields, tuple(extra["sites"]), extra


def external_site(load, spec, predictors, dest):
    """Run a new continuous ordinary-parameter trajectory, leaving independent readback to the review stage."""
    role = spec["group"]
    try:
        case, target, physical = load()
        verify(
            (case is not None) == (target is not None) == spec["physical_verified"],
            "C1 physical forecast availability",
        )
    except times.ERRORS as exc:
        return dict(status="input_verification_failed", reason=f"{type(exc).__name__}: {exc}", role=role)
    if case is None:
        return dict(status="physical_unavailable", physical=physical, role=role)
    try:
        entry = long.evaluate(case, target, predictors, dest)
    except times.ERRORS as exc:
        entry = dict(status="evaluation_failed", reason=f"{type(exc).__name__}: {exc}")
    return dict(entry, physical=physical, role=role)


def predict_site(root, kind, site, ident, physics, context, predictors, dest):
    if kind == "validation":
        row = next(r for r in context["rows"] if r["site"] == site)
        return cross.validation_site(root / long.PANEL, row, ident, physics, predictors, dest)
    if kind == "original":
        old, new, physical, refs = context
        if site in long.SITES:
            return cross.long_site(root, site, old, new, physical, ident, predictors, dest)
        return external_site(lambda: times.load_input(root, refs, site, ident), refs["sites"][site], predictors, dest)
    from . import bridge_scale_data

    return external_site(
        lambda: bridge_scale_data.load_input(root, site, ident), context["sites"][site], predictors, dest
    )


def group_summary(sites, group):
    return dict(
        planned_sites=list(group),
        site_status={s: sites[s]["status"] for s in group},
        **{b: long.means(sites, b, group) for b in long.BACKENDS},
    )


def summarize(kind, sites, fields):
    if kind == "validation":
        return dev.summarize(sites)
    if kind == "original":
        nominal = fields["transfer_roster"]
        return dict(
            original=long.summarize({s: sites[s] for s in long.SITES}),
            b15=group_summary(sites, [s for s, r in nominal.items() if r["rank"] > 4]),
            transfer=group_summary(sites, [s for s, r in nominal.items() if r["rank"] <= 4]),
        )
    return dict(extra=group_summary(sites, list(fields["extra_roster"])))


def assessment_record(args, ident, ids, model, fields, source):
    fit, meta, _, ck = model
    protocol = batch.protocol_digest()
    if args.kind == "validation":
        fields = dict(fields, plan=protocol)
    return dict(
        **ids,
        **fields,
        format=1,
        status="running",
        kind=args.kind,
        name=args.name,
        fit_kind="scale",
        objective=args.name,
        fit_objective=meta["objective"],
        runtime=ident,
        environment=dict(ENV),
        source=source,
        protocol=protocol,
        scale_protocol=protocol_digest(),
        training_protocol=meta["contract"]["protocol"],
        starting=meta["starting"],
        variant=meta["variant"],
        seed=args.seed,
        task=meta["task"],
        mode=meta["mode"],
        group="validation" if args.kind == "validation" else "train",
        fit_path=str(fit.resolve()),
        fit=ck,
        network=meta["network"],
        parameters=meta["parameters"],
        **evaluator.fingerprints(ck, meta["physics"]),
        training_roster=meta["roster"],
        training_windows=meta["contract"]["years"],
        obs=list(OBS),
        sites={},
        builds={},
    )


def check_model_unchanged(root, name, seed, ident, model, source, kind):
    fit, meta, active, ck = model
    b15 = expand.accepted(root)
    extra = accepted_extra(root) if MODELS[name][1] == 36 else None
    model_scope(meta, active, ck, name, seed, ident, b15, extra)
    verify(
        source == source_ids(name, kind)
        and shared_assess.provenance(fit, STEPS, meta["roster"]) == ck
        and sha(fit / meta["checkpoints"][str(STEPS)]["file"]) == ck["weights"],
        "unchanged C1 evaluation sources and model",
    )


def seal(record, digest):
    return capacity.seal(record, digest)


def verify_receipt(record, digest, complete, name, seed, kind, ident, model, fields, planned, source):
    fit, meta, _, ck = model
    verify(
        record["name"] == record["objective"] == name
        and record["fit_kind"] == "scale"
        and record["fit_objective"] == meta["objective"]
        and record["kind"] == kind
        and record["seed"] == seed
        and record["training_protocol"] == meta["contract"]["protocol"]
        and record["scale_protocol"] == protocol_digest()
        and record["starting"] == meta["starting"]
        and Path(record["fit_path"]).resolve() == fit.resolve()
        and tuple(record["sites"]) == planned
        and all(close(record[k], v) for k, v in fields.items()),
        "C1 complete forecast identity and fixed roster",
    )
    evaluator.verify_receipt(record, digest, complete, meta, ck, ident, source, batch.protocol_digest())
    if kind == "validation":
        evaluator.verify_development(record, fields["roster"], record["protocol"])
    elif kind == "original":
        subset = dict(record, sites={s: record["sites"][s] for s in long.SITES})
        evaluator.verify_long(subset, meta, fields["reference_roster"])
    if kind != "validation":
        external = fields["transfer_roster"] if kind == "original" else fields["extra_roster"]
        for site, spec in external.items():
            verify(record["sites"][site]["role"] == spec["group"], "C1 external station role")
    verify(close(record["summary"], summarize(kind, record["sites"], fields)), "C1 saved forecast summary")


def sealed(root, name, seed, kind, ident):
    """Open a sealed positive forecast and check the model and input identities (no trajectory reread)."""
    root = Path(root)
    verify(root.resolve() == ROOT.resolve(), "fixed C1 physical root")
    folder = location(root, name, seed, kind)
    record, digest = weak_directions.complete_report(folder)
    complete = read_json(folder / "complete.json")
    model = load_model(root, name, seed, ident)
    fields, planned, _ = reference_context(root, kind, model)
    source = source_ids(name, kind)
    verify_receipt(record, digest, complete, name, seed, kind, ident, model, fields, planned, source)
    verify(sha(folder / "run.json") == digest and read_json(folder / "complete.json") == complete, "changed C1 receipt")
    check_model_unchanged(root, name, seed, ident, model, source, kind)
    return record, digest


def run(args):
    cpu, wall = process_time(), perf_counter()
    verify(
        args.root.resolve() == ROOT.resolve()
        and args.output.resolve() == location(args.root, args.name, args.seed, args.kind).resolve()
        and not args.output.exists(),
        "fresh registered C1 forward evaluation",
    )
    proc, ident = runtime(args)
    verify(proc.cpu_affinity() == [args.cpu] and all(os.getenv(k) == v for k, v in ENV.items()), "CPU/thread contract")
    model = load_model(args.root, args.name, args.seed, ident)
    fit, meta, _, ck = model
    fields, planned, context = reference_context(args.root, args.kind, model)
    source = source_ids(args.name, args.kind)
    record = assessment_record(args, ident, dict(**identity(args), worktree=worktree_identity()), model, fields, source)
    verify(record["physics"] == meta["physics"], "accepted physical tree")
    predictors = evaluator.predictors(fit, meta, ck, record["builds"])
    verify(set(predictors) == set(long.BACKENDS), "original strict and signed entries")
    args.output.mkdir(parents=True, exist_ok=False)

    def persist():
        memory = proc.memory_info()
        record.update(
            cpu_s=process_time() - cpu,
            wall_s=perf_counter() - wall,
            peak_mib=memory.peak_wset / 2**20,
            peak_private_mib=memory.peak_pagefile / 2**20,
        )
        write(args.output / "run.json", record)
        verify(proc.cpu_affinity() == [args.cpu], "single C1 forecast CPU")

    persist()
    for site in planned:
        begin_cpu, begin_wall = process_time(), perf_counter()
        entry = predict_site(
            args.root, args.kind, site, ident, record["physics"], context, predictors, args.output / site
        )
        entry.update(cpu_s=process_time() - begin_cpu, wall_s=perf_counter() - begin_wall)
        record["sites"][site] = entry
        persist()
        print(args.name, args.seed, args.kind, site, entry["status"], flush=True)
    current, current_planned, _ = reference_context(args.root, args.kind, model)
    verify(current == fields and current_planned == planned, "changed C1 reference release")
    check_model_unchanged(args.root, args.name, args.seed, ident, model, source, args.kind)
    verify(
        protocol_digest() == record["scale_protocol"] and batch.protocol_digest() == record["protocol"],
        "changed C1 protocol",
    )
    record.update(status="complete", summary=summarize(args.kind, record["sites"], fields))
    persist()
    write(args.output / "complete.json", seal(record, sha(args.output / "run.json")))
    return record


if __name__ == "__main__":
    run(cli)
