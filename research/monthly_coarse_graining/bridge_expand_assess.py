"""B15 原开发站与原八长期站评价，读取扩展训练的已封存身份。"""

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
    for name in ("root", "cache", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--kind", choices=("validation", "long"), required=True)
    parser.add_argument("--seed", type=int, choices=(43, 71), required=True)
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
from . import bridge_expand as expand
from . import capacity_assess as capacity
from . import scale_base_assess as cross
from . import seed_assess as evaluator
from . import shared_assess, shared_score, spatial_evidence, weak_directions
from . import window_assess as dev
from . import window_long as long
from .compact_audit import sha
from .compact_run import OBS
from .confirm_inputs import worktree_identity
from .delivery_capture import verify
from .fit_horizon import write
from .fit_water import identity, scripts
from .memory_inputs import runtime

ROOT = original.ROOT
BASE = expand.STUDY
ASSESS = BASE / "assess"
SEEDS = expand.SEEDS
KINDS = ("validation", "long")
STEPS = 1450
OBJECTIVE = "expand"


def protocol_digest():
    digest = sha(expand.PLAN)
    verify(digest == expand.PROTOCOL, "registered B15 protocol")
    return digest


def source_ids():
    return batch.source_ids() | scripts(
        ("bridge_assess", "bridge_expand", "bridge_expand_data", "bridge_expand_fit", "bridge_expand_assess")
    )


def fit_path(root, seed):
    verify(seed in SEEDS, "B15 seed")
    return root / BASE / "fit" / str(seed)


def forecast_path(root, kind, seed):
    verify(kind in KINDS and seed in SEEDS, "B15 prediction scope")
    return root / ASSESS / kind / str(seed)


def acceptance_proof(summary, digest):
    """Keep every nominal new slot, including those retaining six-year training."""
    verify(
        isinstance(digest, str) and len(digest) == 64 and all(c in "0123456789abcdef" for c in digest),
        "B15 accepted-reference digest",
    )
    rows = [{"site": r["site"], "status": r["status"]} for r in summary["rows"]]
    verify(
        len(rows) == len({r["site"] for r in rows}) == expand.COUNT
        and all(
            isinstance(r["site"], str) and r["site"] and isinstance(r["status"], str) and r["status"] for r in rows
        ),
        "B15 nominal expansion roster",
    )
    admitted = sorted(r["site"] for r in rows if r["status"] == "admitted")
    verify(len(admitted) >= 4, "B15 fewer than four newly admitted long stations")
    return dict(report=digest, rows=rows, admitted=admitted)


def accepted(root):
    from . import bridge_expand_data

    summary, digest = bridge_expand_data.accepted(root, rehash=False)
    return acceptance_proof(summary, digest)


def training_sites(meta, historical, kind, seed, acceptance):
    """Verify the expanded years against the old training roster, without changing the B5 gates."""
    verify(
        kind in KINDS
        and seed in SEEDS
        and meta["task"] == historical["task"] == "expanded"
        and meta["mode"] == historical["mode"] == "extended"
        and meta["variant"] == historical["variant"] == "m48"
        and meta["objective"] == OBJECTIVE
        and meta["contract"]["seed"] == historical["contract"]["seed"] == seed
        and meta["contract"]["protocol"] == protocol_digest()
        and meta["contract"]["expansion"] == acceptance["report"]
        and meta["completed"] == historical["completed"] == STEPS
        and meta["control"] is False
        and meta["network"] == historical["network"] == evaluator.network("m48", seed)
        and meta["parameters"] == historical["parameters"] == evaluator.COUNTS["m48"]
        and meta["physics"] == historical["physics"] == long.long_panel.PHYSICS
        and meta["arms"] == historical["arms"] == list(weak_directions.FIT_ARMS)
        and meta["roster"] == historical["roster"]
        and meta["roster"]["group"] == "train"
        and meta["starting"] == historical["starting"]
        and meta["starting"]["step"] == 2900
        and meta["initial"] == historical["initial"]
        and meta["rate"] == historical["rate"] == 0.00025
        and meta["epochs"] == historical["epochs"] == 10
        and meta["batch"] == historical["batch"] == 2,
        "registered B15 final fit and matching original initialization",
    )
    contract, before = meta["contract"], historical["contract"]
    verify(
        contract["schedule"] == before["schedule"]
        and contract["normalization_years"] == before["normalization_years"] == 6
        and contract["updates"] == before["updates"] == STEPS
        and before["total_years"] == 24600,
        "B15 same schedule, normalization and update count",
    )
    rows = meta["roster"]["rows"]
    active = {r["site"] for r in rows if r["status"] == "admitted"}
    verify(len(rows) == len(active) == 58 and set(long.MAIN) <= active, "B15 original training cohort")
    verify(acceptance_proof(acceptance, acceptance["report"]) == acceptance, "B15 expansion proof")
    nominal = {r["site"] for r in acceptance["rows"]}
    admitted = set(acceptance["admitted"])
    verify(
        nominal <= active and nominal.isdisjoint((*long.MAIN, long.OLD_FAILURE, long.EXTRA)),
        "B15 expansion outside registered training remainder",
    )
    expected_old = {s: 24 if s in long.MAIN else 6 for s in active}
    expected = {s: 24 if s in set(long.MAIN) | admitted else 6 for s in active}
    verify(
        before["years"] == expected_old
        and contract["years"] == expected
        and contract["total_years"] == 24600 + 900 * len(admitted),
        "B15 exact admitted training windows",
    )
    return active


def verified_fit(root, seed, kind):
    from . import bridge_expand_fit

    path = fit_path(root, seed)
    admission = accepted(root)
    meta = bridge_expand_fit.verify_fit(root, path)
    old_path = original.historical_path(root, "fit", seed)
    historic, _, old_ck = original.verified_fit(root, old_path, kind, "control")
    active = training_sites(meta, historic, kind, seed, admission)
    ck = shared_assess.provenance(path, STEPS, meta["roster"])
    verify(ck["network"] == meta["network"] and ck["step"] == STEPS, "B15 final M48 weights")
    return path, meta, active, ck, old_ck, admission


def check_unchanged(root, seed, inputs, source):
    fit, meta, _, ck, old_ck, admission = inputs
    verify(
        source == source_ids()
        and protocol_digest() == meta["contract"]["protocol"]
        and accepted(root) == admission
        and shared_assess.provenance(fit, STEPS, meta["roster"]) == ck
        and spatial_evidence.digest(fit / meta["checkpoints"][str(STEPS)]["file"]) == ck["weights"]
        and sha(original.historical_path(root, "fit", seed) / "run.json") == old_ck["report"],
        "changed B15 fit, reference admission or evaluator source",
    )


def run(args):
    wall, cpu = perf_counter(), process_time()
    verify(args.root.resolve() == ROOT.resolve(), "fixed B15 physical root")
    verify(
        args.output.resolve() == forecast_path(args.root, args.kind, args.seed).resolve() and not args.output.exists(),
        "registered fresh B15 assessment directory",
    )
    proc, ident = runtime(args)
    verify(proc.cpu_affinity() == [args.cpu] and all(os.getenv(k) == v for k, v in ENV.items()), "CPU/thread contract")
    inputs = verified_fit(args.root, args.seed, args.kind)
    fit, meta, active, ck, old_ck, admission = inputs
    verify(meta["runtime"] == ident, "B15 training runtime")
    reference_roster = capacity.original_roster(args.root, meta, active, args.kind)
    source, protocol = source_ids(), batch.protocol_digest()
    record = dict(
        **identity(args),
        format=1,
        kind=args.kind,
        fit_kind="expand",
        objective=OBJECTIVE,
        training_protocol=meta["contract"]["protocol"],
        starting=meta["starting"],
        acceptance=admission,
        historical_fit=old_ck,
        variant="m48",
        seed=args.seed,
        task="expanded",
        mode="extended",
        group="validation" if args.kind == "validation" else "train",
        runtime=ident,
        worktree=worktree_identity(),
        environment={k: os.getenv(k) for k in ENV},
        source=source,
        protocol=protocol,
        fit=ck,
        fit_path=str(fit.resolve()),
        network=meta["network"],
        parameters=meta["parameters"],
        **evaluator.fingerprints(ck, meta["physics"]),
        training_roster=meta["roster"],
        training_windows=meta["contract"]["years"],
        obs=list(OBS),
        builds={},
        sites={},
    )
    verify(record["physics"] == meta["physics"], "accepted B15 physical tree")
    panel = args.root / long.PANEL
    if args.kind == "validation":
        roster = original.development_roster(panel, active)
        record.update(roster=roster, plan=protocol, arms=list(dev.ARMS), historical={})
    else:
        old, new, manifests = long.frozen_references(args.root, reference_roster)
        record.update(
            roster=meta["roster"],
            reference_roster=reference_roster,
            physical=manifests,
            windows=long.WINDOWS,
            score_floor=shared_score.FLOOR,
        )
    forecasts = evaluator.predictors(fit, meta, ck, record["builds"])
    args.output.mkdir(parents=True, exist_ok=False)

    def persist():
        record.update(
            cpu_s=process_time() - cpu, wall_s=perf_counter() - wall, peak_mib=proc.memory_info().peak_wset / 2**20
        )
        write(args.output / "run.json", record)
        verify(record["peak_mib"] < 3072 and proc.cpu_affinity() == [args.cpu], "B15 assessment resource bound")

    persist()
    if args.kind == "validation":
        for row in roster["rows"]:
            site = row["site"]
            entry = cross.validation_site(panel, row, ident, record["physics"], forecasts, args.output / site)
            record["sites"][site] = entry
            persist()
            print(args.seed, site, entry["status"], *(entry[b]["status"] for b in dev.BACKENDS), flush=True)
        verify(original.development_roster(panel, active) == roster, "changed development roster")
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
        verify(
            long.frozen_references(args.root, reference_roster)[2] == manifests,
            "changed original long reference receipts",
        )
        summary = long.summarize(record["sites"])
    verify(
        capacity.original_roster(args.root, meta, active, args.kind) == reference_roster,
        "changed reference training roster",
    )
    check_unchanged(args.root, args.seed, inputs, source)
    verify(protocol == batch.protocol_digest(), "changed B5 scoring protocol")
    record.update(status="complete", summary=summary)
    persist()
    write(args.output / "complete.json", capacity.seal(record, sha(args.output / "run.json")))
    return record


if __name__ == "__main__":
    run(cli)
