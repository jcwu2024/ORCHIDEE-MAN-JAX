"""B16 independent six-year weak-direction forecasts on the original training prefix."""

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
KINDS = ("historical", "grouped", "joint", "expand")
SEEDS = (43, 71)
STEPS = dict(historical=1450, grouped=232, joint=232, expand=1450)
ROOT = Path("E:/ORCHIDEE-MAN-JAX")
BASE = Path("outputs/research/monthly_coarse_graining/bridge_644ca7bf/weak")
PLAN = Path(__file__).with_name("BRIDGE_WEAK_PROTOCOL.md")
PLAN_SHA = "8ecdccc94baa3c577e3420f65efc3d5f6c8917dcebd49790abef30eb2d29d25e"


def options(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "cache", "output"):
        cli.add_argument("--" + key, type=Path, required=True)
    cli.add_argument("--kind", required=True, choices=KINDS)
    cli.add_argument("--seed", type=int, choices=SEEDS, required=True)
    cli.add_argument("--cpu", type=int, required=True)
    return cli.parse_args(argv)


# ruff: noqa: E402
if __name__ == "__main__":
    import psutil

    cli = options()
    os.environ.update(ENV)
    psutil.Process().cpu_affinity([cli.cpu])

from . import independent_response as independent
from . import rooted_assess, scale_base_weak, seed_assess, shared_assess, signed_audit, window_weak
from . import weak_directions as weak
from .compact_audit import read_json
from .compact_run import OBS, PARAMS
from .confirm_inputs import worktree_identity
from .delivery_capture import sha, verify
from .fit_horizon import write
from .fit_water import identity, scripts
from .spatial_evidence import digest


def protocol_digest():
    value = sha(PLAN.read_bytes())
    verify(value == PLAN_SHA, "registered B16 protocol")
    return value


def forecast_path(root, kind, seed):
    verify(kind in KINDS and seed in SEEDS, "B16 checkpoint identity")
    return Path(root) / BASE / "forecast" / kind / str(seed)


def source_ids(kind):
    from . import bridge_assess

    base = tuple(dict.fromkeys(weak.SOURCES + ("window_weak", "scale_base_weak", "seed_assess", "bridge_weak")))
    sources = scripts(base) | bridge_assess.source_ids("control")
    if kind in ("grouped", "joint"):
        from . import bridge_pair_assess

        sources |= bridge_pair_assess.source_ids()
    if kind == "expand":
        from . import bridge_expand_assess

        sources |= bridge_expand_assess.source_ids()
    return sources


def training_proof(meta, ck, active, train, kind, seed):
    """Bind the full, actual training population to the independent eight-slot panel."""
    roster = meta["roster"]
    evaluated = {r["site"] for r in train["rows"] if r["status"] == "admitted"}
    admitted = {r["site"] for r in roster["rows"] if r["status"] == "admitted"}
    years = meta["contract"]["years"]
    rows = {row["site"]: row for row in roster["rows"]}
    verify(
        kind in KINDS
        and seed in SEEDS
        and meta["contract"]["seed"] == seed
        and meta["completed"] == ck["step"] == STEPS[kind]
        and meta["variant"] == "m48"
        and meta["network"] == ck["network"] == seed_assess.network("m48", seed)
        and meta["task"] == "expanded"
        and meta["mode"] == "extended"
        and meta["arms"] == list(weak.FIT_ARMS)
        and len(roster["rows"]) == len(admitted) == 58
        and roster["group"] == train["group"] == "train"
        and train["prefix"] == 8
        and len(train["rows"]) == 8
        and len(evaluated) == 7
        and evaluated <= admitted == active == years.keys()
        and all(
            all(rows[r["site"]].get(key) == value for key, value in r.items())
            for r in train["rows"]
            if r["status"] == "admitted"
        )
        and all(y in (6, 24) for y in years.values()),
        "B16 training population, checkpoint, direction scope",
    )
    return dict(
        kind=kind,
        seed=seed,
        fit=ck,
        variant=meta["variant"],
        completed=meta["completed"],
        epochs=meta["epochs"],
        roster=roster,
        arms=meta["arms"],
        starting=meta["starting"],
        network=meta["network"],
        source=meta["source"],
        contract=meta["contract"],
        runtime=meta["runtime"],
    )


def fit_proof(root, train, physics, ident, kind, seed):
    """Use each variant's original fit verifier and its exact registered final path."""
    from . import bridge_assess

    admission = historical = None
    if kind == "historical":
        fit = bridge_assess.historical_path(root, "fit", seed)
        meta, active, ck = bridge_assess.verified_fit(root, fit, "validation", "control")
    elif kind in ("grouped", "joint"):
        from . import bridge_pair_assess

        fit = root / bridge_pair_assess.BASE / "fit" / kind / str(seed)
        meta, active, ck = bridge_pair_assess.verified_fit(root, fit, "validation")
        verify(meta["objective"] == kind, "B16 paired training objective")
        historical = dict(report=meta["starting"]["report"], weights=meta["starting"]["weights"])
    else:
        from . import bridge_expand_assess

        verify(kind == "expand", "B16 trained variants only")
        fit, meta, active, ck, old_ck, admission = bridge_expand_assess.verified_fit(root, seed, "validation")
        historical = dict(report=old_ck["report"], weights=old_ck["weights"])
    verify(
        meta["physics"] == physics
        and meta["runtime"] == ident
        and digest(fit / meta["checkpoints"][str(ck["step"])]["file"]) == ck["weights"],
        "B16 accepted physical tree, training runtime and final checkpoint bytes",
    )
    proof = training_proof(meta, ck, active, train, kind, seed)
    if historical is not None:
        expected = bridge_assess.CONTROL[seed]
        verify(
            historical == dict(report=expected["fit"], weights=expected["weights"]), "same-seed historical checkpoint"
        )
    proof.update(historical=historical, acceptance=admission, receipt=digest(fit / "complete.json"))
    strict = shared_assess.fingerprint("rooted", ck, physics, scripts(rooted_assess.Rooted.sources))
    shared_assess.guard("train", strict, None)
    signed = shared_assess.fingerprint("signed_rooted", ck, physics, scripts(signed_audit.SOURCES))
    return fit.resolve(), meta, proof, strict, signed


def environment(args):
    verify(args.root.resolve() == ROOT.resolve(), "fixed B16 physical root")
    proc, ident = window_weak.setup(args)
    verify(all(os.getenv(k) == v for k, v in ENV.items()), "B16 CPU/thread contract")
    return proc, ident, worktree_identity()


def seal(kind, seed, run_digest):
    return dict(run=run_digest, group="train", kind=kind, seed=seed)


def run(args):
    wall, cpu = perf_counter(), process_time()
    verify(
        args.output.resolve() == forecast_path(args.root, args.kind, args.seed).resolve() and not args.output.exists(),
        "registered fresh B16 forecast directory",
    )
    proc, ident, worktree = environment(args)
    compact, directions, train, entries, input_proof = scale_base_weak.inputs(args.root)
    source, plan = source_ids(args.kind), protocol_digest()
    record = dict(
        **identity(args),
        format=1,
        group="train",
        kind=args.kind,
        seed=args.seed,
        runtime=ident,
        worktree=worktree,
        environment={key: os.getenv(key) for key in ENV},
        source=source,
        plan=plan,
        weak_plan=sha(weak.PLAN.read_bytes()),
        inputs=input_proof,
        roster=train,
        parameters=list(PARAMS),
        channels=list(OBS),
        arms=list(independent.ARM_NAMES),
        sites={},
        builds={},
    )
    fit, meta, proof, strict, signed = fit_proof(args.root, train, record["physics"], ident, args.kind, args.seed)
    record.update(fit_path=str(fit), training=proof, candidate=strict, signed_candidate=signed)
    predictors = seed_assess.predictors(fit, meta, strict["fit"], record["builds"])
    args.output.mkdir(parents=True, exist_ok=False)
    write(args.output / "run.json", record)
    for entry, row in entries:
        record["sites"][row["site"]] = window_weak.record_site(
            args, record, compact, directions, entry, row, predictors, ident
        )
        record.update(
            cpu_s=process_time() - cpu, wall_s=perf_counter() - wall, peak_mib=proc.memory_info().peak_wset / 2**20
        )
        verify(record["peak_mib"] < 2048, "B16 2 GiB memory limit")
        write(args.output / "run.json", record)
    window_weak.check_scope(record, train, entries, input_proof)
    verify(
        fit_proof(args.root, train, record["physics"], ident, args.kind, args.seed)
        == (fit, meta, proof, strict, signed)
        and scale_base_weak.inputs(args.root)[2:] == (train, entries, input_proof),
        "B16 training or weak inputs changed",
    )
    verify(
        source_ids(args.kind) == source
        and protocol_digest() == plan
        and sha(weak.PLAN.read_bytes()) == record["weak_plan"],
        "B16 evaluator changed",
    )
    record["summary"] = weak.execution_summary(record["sites"])
    record.update(
        cpu_s=process_time() - cpu, wall_s=perf_counter() - wall, peak_mib=proc.memory_info().peak_wset / 2**20
    )
    write(args.output / "run.json", record)
    write(args.output / "complete.json", seal(args.kind, args.seed, digest(args.output / "run.json")))
    return record


def verify_receipt(root, folder, record, run_digest, ident, train, entries, input_proof, kind, seed):
    verify(
        folder.resolve() == forecast_path(root, kind, seed).resolve()
        and read_json(folder / "complete.json") == seal(kind, seed, run_digest)
        and record["format"] == 1
        and record["group"] == "train"
        and record["kind"] == kind
        and record["seed"] == seed
        and record["source"] == source_ids(kind)
        and record["plan"] == protocol_digest()
        and record["weak_plan"] == sha(weak.PLAN.read_bytes())
        and record["runtime"] == ident
        and record["environment"] == ENV
        and record["backend"] == "cpu"
        and record["precision"] == "float64"
        and record["physics"] == worktree_identity()["physics"]
        and record["parameters"] == list(PARAMS)
        and record["channels"] == list(OBS)
        and record["arms"] == list(independent.ARM_NAMES),
        "B16 forecast receipt identity",
    )
    window_weak.check_scope(record, train, entries, input_proof)
    fit, _, proof, strict, signed = fit_proof(root, train, record["physics"], ident, kind, seed)
    verify(
        Path(record["fit_path"]).resolve() == fit
        and record["training"] == proof
        and record["candidate"] == strict
        and record["signed_candidate"] == signed
        and weak.execution_summary(record["sites"]) == record["summary"],
        "B16 fit, predictor or completeness changed",
    )


if __name__ == "__main__":
    run(cli)
