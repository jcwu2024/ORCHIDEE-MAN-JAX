"""B15b: forecast the frozen B1 and rank 5–16 training sites with unchanged BASE inputs."""

import argparse
import csv
import hashlib
import json
import os
import re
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
KINDS = ("historical", "expand")
SEEDS = (43, 71)
GROUPS = ("transfer", "added", "other_control", "unavailable")
B2_SUMMARY = "226ba7133d62d291527aa4aba48c9899fb960f3af98a845642d43a2fa16917a2"
ERRORS = (OSError, ValueError, AssertionError, KeyError, FloatingPointError, MemoryError)


def options(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "cache", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--cpu", required=True, type=int)
    parser.add_argument("--kind", required=True, choices=KINDS)
    parser.add_argument("--seed", required=True, type=int, choices=SEEDS)
    parser.add_argument("--reference-sha", help="Optionally require the exact released B15a summary digest")
    return parser.parse_args(argv)


# ruff: noqa: E402
if __name__ == "__main__":
    import psutil

    cli = options()
    os.environ.update(ENV)
    psutil.Process().cpu_affinity([cli.cpu])

from . import bridge_eval as original
from . import bridge_expand as study
from . import bridge_reference as b1
from . import compact_package as package
from . import seed_assess, shared_assess, shared_data, weak_directions
from . import window_long as long
from .compact_audit import sha
from .compact_run import interval
from .confirm_inputs import worktree_identity
from .delivery_capture import verify
from .expand_teacher import load_sealed
from .fit_horizon import write
from .fit_water import identity, scripts
from .memory_inputs import runtime
from .spatial_evidence import close

ROOT = Path("E:/ORCHIDEE-MAN-JAX")
TIMES = study.STUDY / "times"
STEPS = 1450


def forecast_path(root, kind, seed):
    verify(kind in KINDS and seed in SEEDS, "B15b time forecast scope")
    return Path(root) / TIMES / kind / str(seed)


def source_ids(kind):
    verify(kind in KINDS, "B15b source scope")
    names = (
        *original.SOURCES,
        *b1.SOURCES,
        "bridge_expand",
        "bridge_expand_reference",
        "bridge_expand_data",
        "bridge_expand_labels",
        "bridge_expand_times",
    )
    if kind == "expand":
        names += ("bridge_expand_fit",)
    return scripts(tuple(dict.fromkeys(names)))


def row_digest(row):
    return hashlib.sha256(json.dumps(row, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def cohort(plan, transfer, additions):
    """Keep the exact four B1 sites and twelve new slots, including incomplete physical references."""
    verify(
        [r["site"] for r in transfer] == plan["transfer"]
        and [r["site"] for r in additions] == plan["order"]
        and len(transfer) == 4
        and len(additions) == study.COUNT
        and len(set(plan["transfer"] + plan["order"])) == 4 + study.COUNT
        and not set(plan["transfer"] + plan["order"]) & set(long.SITES),
        "B15b distinct frozen time cohorts",
    )
    result = {}
    for rank, row in enumerate((*transfer, *additions), 1):
        site = row["site"]
        status = row["status"]
        physical = row["physical_verified"]
        verify(
            row.get("rank", rank) == rank
            and type(physical) is bool
            and status in ("admitted", "physical_failed", "technical_failed")
            and (status != "admitted" or physical),
            "teacher rank, terminal status or physical admission",
        )
        if rank <= 4:
            group = "transfer"
        elif status == "admitted":
            verify(
                set(row["arms"]) == set(weak_directions.FIT_ARMS)
                and row["arm_status"] == dict.fromkeys(weak_directions.FIT_ARMS, "admitted")
                and row["case"] == row["physical_case"]
                and row["input"] == row["physical_attempt"] == row["attempt"],
                "five-arm training admission is required",
            )
            group = "added"
        else:
            group = "other_control" if physical else "unavailable"
        if rank > 4:
            verify(
                physical == bool(row.get("physical_attempt")) == bool(row.get("control")),
                "physical control has an independent sealed attempt",
            )
        result[site] = dict(
            rank=rank,
            site=site,
            group=group,
            teacher_status=status,
            physical_verified=physical,
            row_sha=row_digest(row),
        )
    return result


def references(root, *, rehash=False):
    """Link the two independently sealed teacher cohorts; never read a training label as a target."""
    from . import bridge_expand_data

    root = Path(root)
    b1_folder = root / original.BRIDGE / "reference"
    b1_plan, b1_selection, b1_candidates = b1.plan_contract(b1_folder)
    b1_report, b1_sha = load_sealed(b1_folder, "reference")
    verify(
        b1_selection == study.REFERENCE
        and b1_plan["order"] == [r["site"] for r in b1_candidates]
        and b1.summary(b1_folder, b1_candidates, b1_selection, rehash=rehash) == b1_report,
        "B1 sealed physical cohort changed",
    )
    plan, selection, candidates = study.plan_contract(root / study.OUTPUT)
    report, digest = bridge_expand_data.accepted(root, rehash=rehash)
    verify(
        plan["transfer"] == b1_plan["order"] and report["selection"] == selection and len(candidates) == study.COUNT,
        "B15a sealed teacher cohort",
    )
    sites = cohort(plan, b1_report["rows"], report["rows"])
    seals = dict(b1_selection=b1_selection, b1_reference=b1_sha, expand_selection=selection, expand_reference=digest)
    return dict(
        sites=sites,
        seals=seals,
        transfer={r["site"]: r for r in b1_report["rows"]},
        transfer_candidates={r["site"]: r for r in b1_candidates},
        additions={r["site"]: r for r in report["rows"]},
        addition_candidates={r["site"]: r for r in candidates},
    )


def attempt_path(folder, site, row):
    path = Path(row["physical_attempt"])
    verify(
        not path.is_absolute()
        and ".." not in path.parts
        and len(path.parts) == 3
        and path.parts[:2] == ("sites", site)
        and re.fullmatch(r"attempt-\d{2}", path.name) is not None,
        "B15a sealed physical attempt path",
    )
    result = (folder / path).resolve()
    verify(result.is_relative_to(folder.resolve()), "physical attempt outside the teacher root")
    return result


def load_input(root, refs, site, ident):
    """Read and hash only the native 48-year case and its independent BASE truth."""
    spec = refs["sites"][site]
    if spec["group"] == "transfer":
        row = refs["transfer"][site]
        folder = root / original.BRIDGE / "reference"
        case, target, proof = original.input_case(
            folder, refs["transfer_candidates"][site], refs["seals"]["b1_selection"], ident
        )
        verify(
            proof["receipt"] == row["receipt_sha256"]
            and proof["status"] == row["status"]
            and (case is not None) == spec["physical_verified"],
            "B1 site release changed",
        )
        return case, target, proof
    row = refs["additions"][site]
    if not spec["physical_verified"]:
        return None, None, dict(status=row["status"], reason=row.get("reason"), row_sha=spec["row_sha"])
    folder = root / study.OUTPUT
    path = attempt_path(folder, site, row)
    from . import bridge_expand_reference

    physical, digest = load_sealed(path, "physical")
    bridge_expand_reference.validate_physical(path, refs["addition_candidates"][site], physical, rehash=True)
    check = row["control"]
    verify(
        digest == row["physical_receipt"]
        and physical["case"]["case"] == row["physical_case"]
        and close(physical, row["checks"])
        and close(physical["control"], check)
        and check["last_clock"] == long.END_CLOCK
        and sha(path / "control" / site / "run.json") == check["receipt"],
        "B15a native physical reference changed",
    )
    expected_case = physical["case"]["case"]
    data, origin, weather = package.load(path / "cases" / site, ident, long.long_panel.PHYSICS, learned=False)
    static, state, params, days, weights, norm = data
    verify(
        weights is None
        and norm is None
        and origin["case"] == expected_case
        and [r["year"] for r in weather["years"]] == list(range(1963, 2011)),
        "B15a unchanged native 48-year case",
    )
    target = package.read_npz(path / "control" / site / "daily.npz", check["daily"])
    case = shared_data.Case(static, state, params, interval(days, int(state.clock), 0, long.DAYS), origin)
    long.verify_case(case, target)
    proof = dict(
        status=row["status"],
        physical=True,
        row_sha=spec["row_sha"],
        attempt=str(path),
        physical_receipt=digest,
        case=expected_case,
        control=check,
    )
    return case, target, proof


def validate_windows(meta, kind, seed, sites):
    active = {r["site"] for r in meta["roster"]["rows"] if r["status"] == "admitted"}
    verify(
        kind in KINDS
        and seed in SEEDS
        and meta["task"] == "expanded"
        and meta["mode"] == "extended"
        and meta["variant"] == "m48"
        and meta["contract"]["seed"] == seed
        and meta["completed"] == STEPS
        and meta["control"] is False
        and meta["network"] == seed_assess.network("m48", seed)
        and meta["parameters"] == seed_assess.COUNTS["m48"]
        and meta["physics"] == long.long_panel.PHYSICS
        and meta["arms"] == list(weak_directions.FIT_ARMS)
        and meta["roster"]["group"] == "train"
        and len(meta["roster"]["rows"]) == len(active) == 58
        and set(sites) | set(long.MAIN) <= active,
        "B15b same seed, final M48 network and training roster",
    )
    added = {s for s, r in sites.items() if r["group"] == "added"}
    years24 = set(long.MAIN) | (added if kind == "expand" else set())
    expected = {s: 24 if s in years24 else 6 for s in active}
    verify(meta["contract"]["years"] == expected, "different B15b training windows")
    if kind == "expand":
        verify(
            meta["objective"] == "expand" and meta["contract"]["protocol"] == study.PROTOCOL,
            "different B15b final objective or protocol",
        )
    return active


def model(root, kind, seed, ident, refs):
    known = original.authorities(root)
    historical, _, old_ck, paths, _ = original.model(root, ("m48", seed, "extended"), known, ident)
    validate_windows(historical, "historical", seed, refs["sites"])
    if kind == "historical":
        return paths["fit"], historical, old_ck
    from . import bridge_expand_fit

    verify(kind == "expand", "B15b model scope")
    path = root / study.STUDY / "fit" / str(seed)
    meta = bridge_expand_fit.verify_fit(root, path)
    validate_windows(meta, kind, seed, refs["sites"])
    ck = shared_assess.provenance(path, STEPS, meta["roster"])
    verify(
        meta["runtime"] == ident
        and meta["roster"] == historical["roster"]
        and meta["starting"] == historical["starting"]
        and meta["starting"]["step"] == 2900
        and meta["initial"] == historical["initial"]
        and meta["rate"] == historical["rate"] == 0.00025
        and meta["epochs"] == historical["epochs"] == 10
        and meta["batch"] == historical["batch"] == 2
        and meta["contract"]["expansion"] == refs["seals"]["expand_reference"]
        and meta["contract"]["schedule"] == historical["contract"]["schedule"]
        and meta["contract"]["normalization_years"] == historical["contract"]["normalization_years"] == 6
        and meta["contract"]["updates"] == historical["contract"]["updates"] == STEPS
        and historical["contract"]["total_years"] == 24600
        and meta["contract"]["total_years"] == 24600 + 900 * sum(r["group"] == "added" for r in refs["sites"].values())
        and ck["network"] == old_ck["network"] == meta["network"]
        and sha(path / meta["checkpoints"][str(STEPS)]["file"]) == ck["weights"],
        "B15b same-seed pretraining, runtime and final weight",
    )
    return path, meta, ck


def previous_b1(root, seed, ck, ident, refs):
    """Bind the already published B2 base forecasts, used only for the identical historical fit."""
    folder = root / original.BRIDGE / "eval"
    summary, digest = weak_directions.complete_report(folder / "summary")
    verify(digest == B2_SUMMARY and summary["selection"] == study.REFERENCE, "changed B2 forecast summary")
    index = folder / "summary" / "BRIDGE_EVAL_RUNS.tsv"
    verify(sha(index) == summary["tables"]["RUNS"]["sha"], "changed B2 work table")
    with index.open(encoding="utf8", newline="") as stream:
        rows = [
            r
            for r in csv.DictReader(stream, delimiter="\t")
            if (r["family"], r["seed"], r["mode"]) == ("m48", str(seed), "extended")
        ]
    verify(len(rows) == 1 and rows[0]["fit"] == ck["report"] and rows[0]["weights"] == ck["weights"], "B2 final fit")
    path = folder / original.suffix(("m48", seed, "extended"))
    record, run_sha = weak_directions.complete_report(path)
    verify(
        run_sha == rows[0]["run"]
        and record["fit"] == ck
        and record["runtime"] == ident
        and record["model"] == ["m48", seed, "extended"]
        and record["origin_batch_summary"] == original.SUMMARY
        and record["selection"] == refs["seals"]["b1_selection"]
        and tuple(record["sites"]) == tuple(refs["transfer"])
        and record["source"] == scripts((*original.SOURCES, "bridge_reference")),
        "changed historical B1 zero-change authority",
    )
    return path, record, run_sha


def repeat_b1(previous, site, case, target, physical, outcomes):
    """Repeat original successful trajectories and their exact scientific failure statuses."""
    folder, record, digest = previous
    saved = record["sites"][site]
    verify(close(saved["physical"], physical), "historical B1 physical input changed")
    old = original.readback_site(case, target, saved, folder / site)
    checks = {}
    for backend in long.BACKENDS:
        prior = saved["backends"][backend]
        check = weak_directions.repeat_check(folder / site, backend, "base", prior, outcomes[backend])
        score_passed = close(old[backend][2].get("periods"), outcomes[backend][2].get("periods"))
        checks[backend] = dict(check, score_passed=score_passed, passed=check["passed"] and score_passed)
    return dict(report=digest, checks=checks, passed=all(v["passed"] for v in checks.values()))


def prior_to_verification(entry):
    """Reuse original readback status even when the saved site failed a later review."""
    if entry["status"] == "verification_failed":
        return dict(entry, status=entry["forecast_status"])
    return entry


def evaluate_site(root, refs, site, ident, predictors, dest, previous=None):
    try:
        case, target, physical = load_input(root, refs, site, ident)
    except ERRORS as exc:
        return dict(status="input_verification_failed", reason=f"{type(exc).__name__}: {exc}")
    if case is None:
        return dict(status="physical_unavailable", physical=physical)
    try:
        entry = long.evaluate(case, target, predictors, dest)
    except ERRORS as exc:
        return dict(status="evaluation_failed", reason=f"{type(exc).__name__}: {exc}", physical=physical)
    entry["physical"] = physical
    try:
        outcomes = original.readback_site(case, target, entry, dest)
        if previous is not None:
            entry["control"] = repeat_b1(previous, site, case, target, physical, outcomes)
            verify(entry["control"]["passed"], "B15b frozen B1 zero-change forecast")
    except ERRORS as exc:
        entry.update(
            forecast_status=entry["status"],
            status="verification_failed",
            verification_reason=f"{type(exc).__name__}: {exc}",
        )
    return entry


def check_unchanged(root, kind, path, meta, ck, refs, source):
    current = references(root, rehash=False)
    verify(
        current["seals"] == refs["seals"]
        and current["sites"] == refs["sites"]
        and source_ids(kind) == source
        and sha(study.PLAN) == study.PROTOCOL
        and shared_assess.provenance(path, STEPS, meta["roster"]) == ck
        and sha(path / meta["checkpoints"][str(STEPS)]["file"]) == ck["weights"],
        "B15b changed model, reference or source",
    )


def run(args):
    wall, cpu = perf_counter(), process_time()
    proc, ident = runtime(args)
    worktree = worktree_identity()
    verify(
        args.root.resolve() == ROOT.resolve()
        and args.output.resolve() == forecast_path(args.root, args.kind, args.seed).resolve()
        and proc.cpu_affinity() == [args.cpu]
        and all(os.getenv(k) == v for k, v in ENV.items())
        and sha(study.PLAN) == study.PROTOCOL,
        "B15b scope, numerical environment and protocol",
    )
    source = source_ids(args.kind)
    refs = references(args.root, rehash=False)
    verify(
        args.reference_sha is None or args.reference_sha == refs["seals"]["expand_reference"], "unexpected B15a release"
    )
    path, meta, ck = model(args.root, args.kind, args.seed, ident, refs)
    previous = previous_b1(args.root, args.seed, ck, ident, refs) if args.kind == "historical" else None
    args.output.mkdir(parents=True, exist_ok=False)
    record = dict(
        **identity(args),
        format=1,
        status="running",
        worktree=worktree,
        source=source,
        protocol=study.PROTOCOL,
        references=refs["seals"],
        roster=refs["sites"],
        runtime=ident,
        environment={k: os.getenv(k) for k in ENV},
        kind=args.kind,
        seed=args.seed,
        fit_path=str(path.resolve()),
        fit=ck,
        training_windows=meta["contract"]["years"],
        zero_control=previous[2] if previous is not None else None,
        controls_passed=None,
        sites={},
        builds={},
    )
    predictors = seed_assess.predictors(path, meta, ck, record["builds"])

    def persist():
        record.update(
            cpu_s=process_time() - cpu, wall_s=perf_counter() - wall, peak_mib=proc.memory_info().peak_wset / 2**20
        )
        write(args.output / "run.json", record)

    persist()
    for site, spec in refs["sites"].items():
        control = previous if spec["group"] == "transfer" else None
        if previous is not None and spec["group"] != "transfer" and record["controls_passed"] is False:
            entry = dict(status="control_blocked", reason="historical B1 zero-change verification failed")
        else:
            entry = evaluate_site(args.root, refs, site, ident, predictors, args.output / site, control)
        record["sites"][site] = entry
        if previous is not None and spec["rank"] == 4:
            record["controls_passed"] = all(
                r.get("control", {}).get("passed", False) and r["status"] in ("ok", "model_failed")
                for r in record["sites"].values()
            )
        persist()
        print(args.kind, args.seed, site, entry["status"], flush=True)
    check_unchanged(args.root, args.kind, path, meta, ck, refs, source)
    record["status"] = "complete"
    persist()
    write(args.output / "complete.json", dict(run=sha(args.output / "run.json")))
    return record


if __name__ == "__main__":
    run(cli)
