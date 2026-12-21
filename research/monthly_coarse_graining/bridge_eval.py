"""Replay the 24 frozen checkpoints on the additional four training sites."""

import argparse
import csv
import os
import subprocess
from itertools import product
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
FAMILIES = ("m48", "m96", "attention", "timescale")
SEEDS = (43, 71)
MODES = ("short", "more", "extended")
GRID = tuple(product(FAMILIES, SEEDS, MODES))
CONTROL = ("m48", 43, "short")
CONTROL_SITE = "021.0-111.0"
CONTROL_RECEIPT = "control_checked"
BASE = Path("outputs/research/monthly_coarse_graining")
BRIDGE = BASE / "bridge_644ca7bf"
BATCH = BASE / "batch_581e58bf"
CHECKOUT = "5f05bee4c46fd4993e8184f932dfe672a1541b9e"
SUMMARY = "bdc590666f2650ba7d0e5b0419994b3f954b8cc88628f36d8abfbd915a8266d3"
PROTOCOL = Path(__file__).with_name("BRIDGE_PROTOCOL.md")


def options(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "cache", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--cpu", type=int, choices=range(16, 20), required=True)
    parser.add_argument("--control", action="store_true")
    parser.add_argument("--cases", nargs="+")
    parser.add_argument("--protocol-sha")
    parser.add_argument("--selection-sha")
    return parser.parse_args(argv)


# Establish the original numerical environment before importing NumPy or JAX.
# ruff: noqa: E402
if __name__ == "__main__":
    import psutil

    cli = options()
    os.environ.update(ENV)
    psutil.Process().cpu_affinity([cli.cpu])

import numpy as np

from . import batch_assess, batch_review, seed_assess, shared_data, signed_audit, weak_directions
from . import compact_package as package
from . import window_long as long
from . import window_review as review
from .compact_audit import read_json, sha
from .compact_run import interval
from .confirm_inputs import worktree_identity
from .delivery_capture import verify
from .fit_horizon import write
from .fit_water import identity, scripts
from .memory_inputs import runtime
from .spatial_evidence import close

SOURCES = tuple(dict.fromkeys(batch_review.SOURCES + long.SOURCES + ("bridge_eval",)))


def suffix(key):
    family, seed, mode = key
    return Path(mode, family, str(seed))


def authorities(root):
    """Read the sealed batch work index. No development or test trajectories are opened."""
    path = root / BATCH / "summary"
    seal = read_json(path / "complete.json")
    verify(seal["run"] == SUMMARY, "different frozen batch summary")
    record = read_json(path / "run.json", SUMMARY)
    verify(record["counts"]["work"] == 60 and sha(path / "work.tsv") == seal["work"], "batch work index")
    with (path / "work.tsv").open(encoding="utf8", newline="") as stream:
        rows = {}
        for row in csv.DictReader(stream, delimiter="\t"):
            if row["task"] != "expanded" or int(row["seed"]) not in SEEDS:
                continue
            key = (row["family"], int(row["seed"]), row["mode"])
            verify(key in GRID and key not in rows, "duplicate or unexpected batch model")
            rows[key] = row
    verify(set(rows) == set(GRID), "all 24 checkpoints registered")
    return rows, record["proof"]


def model(root, key, authorities_, ident):
    rows, proof = authorities_
    family, seed, mode = key
    expected = rows[key]
    paths = batch_review.locate(root, (family, "expanded", seed, mode))
    path = paths["fit"]
    assessor = seed_assess if mode == "short" else batch_assess
    meta, sites, ck = assessor.verified_fit(root, path, "long")
    verify(
        meta["variant"] == family
        and meta["contract"]["seed"] == seed
        and meta["mode"] == mode
        and meta["task"] == "expanded"
        and meta["runtime"] == ident
        and ck["step"] == int(expected["end"])
        and ck["report"] == expected["training_report"] == proof[str(path)]
        and ck["weights"] == expected["weights"]
        and sha(path / meta["checkpoints"][str(ck["step"])]["file"]) == ck["weights"],
        "frozen checkpoint, final step or runtime",
    )
    return meta, sites, ck, paths, assessor


def check_training_sites(meta, active, sites):
    verify(
        len(sites) == len(set(sites)) == 4
        and set(sites) <= active
        and not set(sites) & set(long.SITES)
        and all(meta["contract"]["years"][site] == 6 for site in sites),
        "only the four previously six-year training sites",
    )


def readback_site(case, target, entry, folder):
    """Keep the same independent day, terminal state, closure and parity readback gates."""
    long.verify_case(case, target)
    np.testing.assert_array_equal(entry["parameters"], case.params)
    reference = package.read_npz(folder / "reference.npz", entry["reference"])
    for name in ("clock", "obs", "carbon.valid"):
        np.testing.assert_array_equal(reference[name], target[name])
    outcomes = {}
    for backend in long.BACKENDS:
        path = folder / backend
        saved = entry["backends"][backend]
        attempt = read_json(path / "attempt.json", saved["attempt_receipt"])
        verify(
            close(attempt, {k: v for k, v in saved.items() if k not in ("periods", "attempt_receipt")}),
            "forecast attempt evidence",
        )
        out = outcomes[backend] = review.prediction(path, "base", saved, case, backend)
        if out[0] is None:
            verify("periods" not in saved, "scored failed forecast")
        else:
            verify(close(long.periods(target["obs"], out[0]["obs"]), saved["periods"]), "period metrics readback")
    parity = weak_directions.overlap(**outcomes)
    verify(close(parity, entry["comparison"]), "entry-point comparison readback")
    verify(parity["status"] != "overlap" or parity["passed"], "strict/signed entry-point disagreement")
    verify((entry["status"] == "ok") == all(v[0] is not None for v in outcomes.values()), "long pair status")
    return outcomes


def control(args, ident, authorities_):
    meta, _, ck, paths, _ = model(args.root, CONTROL, authorities_, ident)
    historical, digest = weak_directions.complete_report(paths["long"])
    rows, proof = authorities_
    verify(
        digest == rows[CONTROL]["long_report"] == proof[str(paths["long"])]
        and historical["fit"] == ck
        and historical["runtime"] == ident,
        "known historical long forecast",
    )
    status = long.long_shared.fixed_physics(args.root / long.OLD_LONG, CONTROL_SITE)[1]
    case, target, physical = long.old_input(args.root, CONTROL_SITE, status, ident)
    original = historical["sites"][CONTROL_SITE]
    verify(close(original["physical"], physical), "historical physical truth")
    old = readback_site(case, target, original, paths["long"] / CONTROL_SITE)
    builds = {}
    predictors = seed_assess.predictors(paths["fit"], meta, ck, builds)
    outcome = long.evaluate(case, target, predictors, args.output / CONTROL_SITE)
    new = readback_site(case, target, outcome, args.output / CONTROL_SITE)
    checks = {}
    for backend in long.BACKENDS:
        before, before_end, before_row = old[backend]
        after, after_end, after_row = new[backend]
        verify(before is not None and after is not None, "historical control must complete both entries")
        checks[backend] = signed_audit.compare_success(before, before_end, after, after_end)
        verify(checks[backend]["passed"] and close(before_row["periods"], after_row["periods"]), "control changed")
        # Closure and clock audit are rechecked against raw arrays by readback_site.
        keys = ("clock", "carbon.valid")
        for name in keys:
            np.testing.assert_array_equal(before[name], after[name])
    verify(sha(paths["fit"] / meta["checkpoints"][str(ck["step"])]["file"]) == ck["weights"], "control weight changed")
    return dict(
        site=CONTROL_SITE,
        model=CONTROL,
        checkpoint=ck,
        fit_path=str(paths["fit"]),
        old_report=digest,
        physical=physical,
        builds=builds,
        checks=checks,
        outcome=outcome,
    )


def input_case(folder, row, selection, ident):
    """Load an admitted terminal reference only after its B1 physical checks."""
    from . import bridge_reference as reference

    site = row["site"]
    report, receipt = reference.validate_site(folder, row, selection, rehash=True)
    physical = dict(receipt=receipt, status=report["status"])
    if report["status"] != "admitted":
        return None, None, dict(**physical, report=report)
    path = (folder / report["input"]).resolve()
    verify(path.is_relative_to(folder.resolve()), "sealed input stays in the reference output")
    check = report["checks"]["control"]
    data, origin, weather = package.load(path / "cases" / site, ident, long.long_panel.PHYSICS, learned=False)
    static, state, params, days, weights, norm = data
    verify(
        weights is None
        and norm is None
        and [x["year"] for x in weather["years"]] == list(range(1963, 2011))
        and check["last_clock"] == long.END_CLOCK,
        "native 48-year fixed reference",
    )
    target = package.read_npz(path / "control" / site / "daily.npz", check["daily"])
    case = shared_data.Case(static, state, params, interval(days, int(state.clock), 0, long.DAYS), origin)
    long.verify_case(case, target)
    return case, target, dict(**physical, input=str(path), checks=report["checks"])


def run_model(args, key, ident, authorities_, reference, source, proc):
    wall, cpu = perf_counter(), process_time()
    folder, selection, inputs = reference
    meta, active, ck, paths, assessor = model(args.root, key, authorities_, ident)
    check_training_sites(meta, active, tuple(inputs))
    dest = args.output / suffix(key)
    dest.mkdir(parents=True, exist_ok=False)
    record = dict(
        **identity(args),
        format=1,
        status="running",
        worktree=worktree_identity(),
        source=source,
        protocol=args.protocol_sha,
        selection=selection,
        model=key,
        fit_path=str(paths["fit"]),
        fit=ck,
        origin_batch_summary=SUMMARY,
        training_windows=meta["contract"]["years"],
        runtime=ident,
        environment={k: os.getenv(k) for k in ENV},
        builds={},
        sites={},
    )
    origin_source, origin_protocol = assessor.source_ids(), assessor.protocol_digest()
    forecasts = seed_assess.predictors(paths["fit"], meta, ck, record["builds"])

    def persist():
        record.update(
            cpu_s=process_time() - cpu, wall_s=perf_counter() - wall, peak_mib=proc.memory_info().peak_wset / 2**20
        )
        write(dest / "run.json", record)

    persist()
    for site, (case, target, physical) in inputs.items():
        if case is None:
            item = dict(status=physical["status"], physical=physical)
        else:
            item = long.evaluate(case, target, forecasts, dest / site)
            try:
                readback_site(case, target, item, dest / site)
            except (AssertionError, ValueError, KeyError) as exc:
                # Preserve both attempted archives and the scientific verification failure.
                item.update(
                    forecast_status=item["status"],
                    status="verification_failed",
                    verification_reason=f"{type(exc).__name__}: {exc}",
                )
            item["physical"] = physical
        record["sites"][site] = item
        persist()
        print(key, site, item["status"], {k: v["status"] for k, v in item.get("backends", {}).items()}, flush=True)
    assessor.check_unchanged(paths["fit"], meta, ck, origin_source, origin_protocol)
    verify(
        source == scripts((*SOURCES, "bridge_reference"))
        and sha(PROTOCOL) == args.protocol_sha
        and sha(folder / "selection.json") == selection,
        "forecast source, protocol or physical selection changed",
    )
    record["status"] = "complete"
    persist()
    write(dest / "complete.json", dict(run=sha(dest / "run.json")))
    return record


def run(args):
    wall, cpu = perf_counter(), process_time()
    proc, ident = runtime(args)
    worktree_identity()
    verify(args.root.resolve() == Path("E:/ORCHIDEE-MAN-JAX"), "fixed physical root")
    subprocess.run(["git", "merge-base", "--is-ancestor", CHECKOUT, "HEAD"], check=True)
    verify(proc.cpu_affinity() == [args.cpu] and all(os.getenv(k) == v for k, v in ENV.items()), "CPU/thread contract")
    known = authorities(args.root)
    if args.control:
        verify(
            args.cases is None and args.protocol_sha is None and args.selection_sha is None, "historical control only"
        )
        args.output.mkdir(parents=True, exist_ok=False)
        source = scripts(SOURCES)
        result = control(args, ident, known)
        verify(scripts(SOURCES) == source, "control source changed")
        record = dict(
            **identity(args),
            runtime=ident,
            source=source,
            **result,
            cpu_s=process_time() - cpu,
            wall_s=perf_counter() - wall,
            peak_mib=proc.memory_info().peak_wset / 2**20,
        )
        write(args.output / "run.json", record)
        write(args.output / "complete.json", dict(run=sha(args.output / "run.json")))
        print("control", CONTROL, {b: v["max_abs"] for b, v in result["checks"].items()}, flush=True)
        return

    from . import bridge_reference

    verify(args.protocol_sha and sha(PROTOCOL) == args.protocol_sha and args.selection_sha, "frozen bridge protocol")
    verify(args.output.resolve() == (args.root / BRIDGE / "eval").resolve(), "registered new results location")
    historical, control_sha = weak_directions.complete_report(args.output / CONTROL_RECEIPT)
    verify(
        historical["source"] == scripts(SOURCES) and all(v["passed"] for v in historical["checks"].values()),
        "unchanged historical control required",
    )
    tags = {suffix(k).as_posix(): k for k in GRID}
    verify(
        args.cases and len(set(args.cases)) == len(args.cases) and set(args.cases) <= tags.keys(),
        "registered model tags",
    )
    folder = args.root / BRIDGE / "reference"
    plan, selection, rows = bridge_reference.plan_contract(folder)
    verify(selection == args.selection_sha and len(rows) == len(plan["order"]) == 4, "fixed physical selection")
    sources = scripts((*SOURCES, "bridge_reference"))
    load_wall, load_cpu = perf_counter(), process_time()
    inputs = {row["site"]: input_case(folder, row, selection, ident) for row in rows}
    input_wall_s, input_cpu_s = perf_counter() - load_wall, process_time() - load_cpu
    verify(list(inputs) == plan["order"], "physical site order")
    workers = args.output / "workers"
    workers.mkdir(exist_ok=True)
    worker = workers / f"cpu{args.cpu}"
    worker.mkdir(exist_ok=False)
    account = dict(
        **identity(args),
        status="running",
        source=sources,
        runtime=ident,
        protocol=args.protocol_sha,
        selection=selection,
        control=control_sha,
        physical_sites={site: values[2]["receipt"] for site, values in inputs.items()},
        cases=args.cases,
        input_cpu_s=input_cpu_s,
        input_wall_s=input_wall_s,
        completed={},
    )

    def worker_persist():
        account.update(
            cpu_s=process_time() - cpu,
            wall_s=perf_counter() - wall,
            peak_mib=proc.memory_info().peak_wset / 2**20,
        )
        write(worker / "run.json", account)

    worker_persist()
    for tag in args.cases:
        record = run_model(args, tags[tag], ident, known, (folder, selection, inputs), sources, proc)
        path = args.output / suffix(tags[tag])
        account["completed"][tag] = dict(
            report=sha(path / "run.json"),
            cpu_s=record["cpu_s"],
            wall_s=record["wall_s"],
        )
        worker_persist()
    account["status"] = "complete"
    worker_persist()
    write(worker / "complete.json", dict(run=sha(worker / "run.json")))


if __name__ == "__main__":
    run(cli)
