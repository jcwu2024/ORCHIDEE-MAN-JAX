"""B5: 同一冻结开发站及长期站上核查辅助目标训练的末步。"""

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
    for name in ("root", "cache", "output", "fit"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--kind", choices=("validation", "long"), required=True)
    parser.add_argument("--fit-kind", choices=("bridge", "control"), required=True)
    parser.add_argument("--cpu", type=int, required=True)
    return parser.parse_args(argv)


# Fix precision, threading and CPU before importing the numerical modules.
# ruff: noqa: E402
if __name__ == "__main__":
    import psutil

    cli = options()
    os.environ.update(ENV)
    psutil.Process().cpu_affinity([cli.cpu])

from . import batch_assess as batch
from . import batch_recheck as independent_score
from . import capacity_assess as capacity
from . import scale_base_assess as cross
from . import seed_assess as seed
from . import shared_assess, shared_score, spatial_evidence, weak_directions
from . import window_assess as dev
from . import window_long as long
from . import window_review as review
from .compact_audit import read_json
from .compact_run import OBS
from .confirm_inputs import worktree_identity
from .delivery_capture import verify
from .fit_horizon import write
from .fit_water import identity, scripts
from .memory_inputs import runtime

ROOT = Path("E:/ORCHIDEE-MAN-JAX")
BRIDGE = long.BASE / "bridge_644ca7bf"
HISTORICAL = long.BASE / "batch_581e58bf"
DEVELOPMENT = independent_score.DEV
DEV_FAILURE = "229.0-117.0"
# BATCH_WORK.tsv, M48 / expanded / extended (the sealed ordinary objective).
CONTROL = {
    43: dict(
        fit="bc824e2b74ff0529ed069f368dbf63999b3672dc969afe566d7fd5789251f27d",
        weights="60e1fe68d301470a55aefd1003c265e5bc1f0d9fd2d3d95c3c52cd245154b7d5",
        validation="64d9546533348d724a0e6557ec902b9181f4d066ccf633b9c2afd9c499f7dd47",
        long="93f12d7fa569f190738827ad374ecc5b65c3cd3b7d341cb28116602d0b1bd4b9",
    ),
    71: dict(
        fit="ae82226fda7f4cd790febd5946709401436450433282265b58ba9c1b713d5619",
        weights="f1e3dc04b4dc6411e7e96d5ea3284efbe1296c0b5119613d6cc7a3cba9edc6d8",
        validation="dd1e244a199eee7af407e89a1c7127d574a7cf9e6e2736a111ea369efb040b73",
        long="fe54e2d5be62aa6cd19b4cc4e259f619d6fe357a860c6081f81fc42bed4d5d40",
    ),
}


def historical_path(root, kind, seed_value):
    verify(kind in ("fit", "validation", "long") and seed_value in CONTROL, "historical M48 comparison")
    return root / HISTORICAL / kind / "extended" / "expanded" / "m48" / str(seed_value)


def source_ids(fit_kind):
    sources = batch.source_ids()
    names = ("bridge_assess", "batch_recheck")
    if fit_kind == "bridge":
        names += ("bridge_train",)
    return sources | scripts(names)


def training_sites(meta, kind):
    verify(
        meta["task"] == "expanded"
        and meta["mode"] == "extended"
        and meta["variant"] == "m48"
        and meta["contract"]["seed"] in CONTROL,
        "B5 requires the 58-site M48 extended final fit, seed 43 or 71",
    )
    return batch.training_sites(meta, kind)


def verified_fit(root, fit, kind, fit_kind):
    fit = Path(fit).resolve()
    verify(kind in ("validation", "long") and fit_kind in ("bridge", "control"), "B5 assessment scope")
    if fit_kind == "control":
        permitted = [s for s in CONTROL if fit == historical_path(root, "fit", s).resolve()]
        verify(len(permitted) == 1, "explicit historical M48 fit")
        meta, active, ck = batch.verified_fit(root, fit, kind)
        expected = CONTROL[permitted[0]]
        verify(
            meta["contract"]["seed"] == permitted[0]
            and ck["report"] == expected["fit"]
            and ck["weights"] == expected["weights"],
            "changed historical M48 checkpoint",
        )
    else:
        from . import bridge_train

        verify(fit.is_relative_to((root / BRIDGE).resolve()), "B5 training result root")
        meta = bridge_train.verify_fit(root, fit)
        active = training_sites(meta, kind)
        ck = shared_assess.provenance(fit, meta["completed"], meta["roster"])
        verify(ck["network"] == meta["network"] and meta.get("objective"), "B5 training objective and weights")
    verify(active == training_sites(meta, kind), "fixed B5 training roster")
    return meta, active, ck


def objective(meta, fit_kind):
    return "historical" if fit_kind == "control" else meta["objective"]


def check_unchanged(fit, meta, ck, source, protocol, fit_kind):
    verify(
        source == source_ids(fit_kind)
        and protocol == batch.protocol_digest()
        and shared_assess.provenance(fit, meta["completed"], meta["roster"]) == ck
        and spatial_evidence.digest(fit / meta["checkpoints"][str(meta["completed"])]["file"]) == ck["weights"],
        "changed B5 checkpoint, protocol or evaluator source",
    )


def development_roster(panel, active):
    roster = cross.development_roster(panel, active)
    verify(
        {r["site"] for r in roster["rows"] if r["status"] == "admitted"} == set(DEVELOPMENT)
        and {r["site"] for r in roster["rows"] if r["status"] != "admitted"} == {DEV_FAILURE},
        "fixed seven development sites and physical failure 229",
    )
    return roster


def run(args):
    wall, cpu = perf_counter(), process_time()
    verify(args.root.resolve() == ROOT.resolve(), "fixed physical data root")
    destination = (args.root / BRIDGE).resolve()
    if args.fit_kind == "control":
        destination /= "assess_control"
    verify(
        args.output.resolve().is_relative_to(destination) and not args.output.exists(), "new B5 assessment directory"
    )
    proc, ident = runtime(args)
    verify(proc.cpu_affinity() == [args.cpu] and all(os.getenv(k) == v for k, v in ENV.items()), "CPU/thread contract")
    worktree = worktree_identity()

    meta, active, ck = verified_fit(args.root, args.fit, args.kind, args.fit_kind)
    original = capacity.original_roster(args.root, meta, active, args.kind)
    source, protocol = source_ids(args.fit_kind), batch.protocol_digest()
    record = dict(
        **identity(args),
        format=1,
        kind=args.kind,
        fit_kind=args.fit_kind,
        objective=objective(meta, args.fit_kind),
        training_protocol=meta["contract"]["protocol"],
        variant=meta["variant"],
        seed=meta["contract"]["seed"],
        task=meta["task"],
        mode=meta["mode"],
        group="validation" if args.kind == "validation" else "train",
        runtime=ident,
        worktree=worktree,
        environment={k: os.getenv(k) for k in ENV},
        source=source,
        protocol=protocol,
        fit=ck,
        fit_path=str(args.fit.resolve()),
        network=meta["network"],
        parameters=meta["parameters"],
        **seed.fingerprints(ck, meta["physics"]),
        training_roster=meta["roster"],
        training_windows=meta["contract"]["years"],
        obs=list(OBS),
        builds={},
        sites={},
    )
    verify(record["physics"] == meta["physics"], "accepted physical tree")
    panel = args.root / long.PANEL
    if args.kind == "validation":
        roster = development_roster(panel, active)
        record.update(roster=roster, plan=protocol, arms=list(dev.ARMS), historical={})
    else:
        old, new, manifests = long.frozen_references(args.root, original)
        record.update(
            roster=meta["roster"],
            reference_roster=original,
            physical=manifests,
            windows=long.WINDOWS,
            score_floor=shared_score.FLOOR,
        )
    forecasts = seed.predictors(args.fit, meta, ck, record["builds"])
    args.output.mkdir(exist_ok=False, parents=True)

    def persist():
        record.update(
            cpu_s=process_time() - cpu, wall_s=perf_counter() - wall, peak_mib=proc.memory_info().peak_wset / 2**20
        )
        write(args.output / "run.json", record)
        verify(record["peak_mib"] < 3072, "B5 assessment memory limit")

    persist()
    if args.kind == "validation":
        for row in roster["rows"]:
            site = row["site"]
            entry = cross.validation_site(panel, row, ident, record["physics"], forecasts, args.output / site)
            record["sites"][site] = entry
            persist()
            print(site, entry["status"], *(f"{b}={entry[b]['status']}" for b in dev.BACKENDS), flush=True)
        verify(development_roster(panel, active) == roster, "development roster changed")
        summary = dev.summarize(record["sites"])
    else:
        for site in long.SITES:
            entry = cross.long_site(args.root, site, old, new, manifests, ident, forecasts, args.output / site)
            record["sites"][site] = entry
            persist()
            print(
                site,
                entry["role"],
                entry["status"],
                {k: v["status"] for k, v in entry.get("backends", {}).items()},
                flush=True,
            )
        _, _, current = long.frozen_references(args.root, original)
        verify(current == manifests, "long reference receipts changed")
        summary = long.summarize(record["sites"])
    verify(
        capacity.original_roster(args.root, meta, active, args.kind) == original, "reference training roster changed"
    )
    check_unchanged(args.fit, meta, ck, source, protocol, args.fit_kind)
    record.update(status="complete", summary=summary)
    persist()
    write(args.output / "complete.json", capacity.seal(record, spatial_evidence.digest(args.output / "run.json")))
    return record


def readback(root, folder, ident):
    """逐日、终态和物理标签读回，严格与有符号入口保持各自分母。"""
    root, folder = Path(root), Path(folder)
    verify(root.resolve() == ROOT.resolve(), "fixed physical data root")
    verify(folder.resolve().is_relative_to((root / BRIDGE).resolve()), "B5 assessment root")
    record, digest = weak_directions.complete_report(folder)
    fit, kind, fit_kind = Path(record["fit_path"]), record["kind"], record["fit_kind"]
    meta, active, ck = verified_fit(root, fit, kind, fit_kind)
    source, protocol = source_ids(fit_kind), batch.protocol_digest()
    verify(
        record["objective"] == objective(meta, fit_kind)
        and record["training_protocol"] == meta["contract"]["protocol"],
        "B5 fit label",
    )
    seed.verify_receipt(record, digest, read_json(folder / "complete.json"), meta, ck, ident, source, protocol)
    original = capacity.original_roster(root, meta, active, kind)
    if kind == "validation":
        seed.verify_development(record, development_roster(root / long.PANEL, active), protocol)
        successful = review.check_validation(root, folder, record, ident, {})
    else:
        seed.verify_long(record, meta, original)
        successful = review.check_long(root, folder, record, ident)
    verify(
        spatial_evidence.digest(folder / "run.json") == digest
        and read_json(folder / "complete.json") == capacity.seal(record, digest),
        "forecast receipts changed during readback",
    )
    check_unchanged(fit, meta, ck, source, protocol, fit_kind)
    return record, digest, successful


if __name__ == "__main__":
    run(cli)
