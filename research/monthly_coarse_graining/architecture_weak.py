"""Original seven training-site weak directions for the attention and timescale architectures."""

import argparse
from pathlib import Path
from time import perf_counter, process_time

from . import architecture_predict, capacity_weak, independent_response, scale_base_weak, shared_assess, window_weak
from . import weak_directions as weak
from . import weak_directions_compare as comparison
from .compact_run import OBS, PARAMS
from .delivery_capture import sha, verify
from .fit_horizon import write
from .fit_water import identity, scripts

PLAN = Path(__file__).with_name("ARCHITECTURE_PROTOCOL.md")
SOURCES = tuple(
    dict.fromkeys(
        architecture_predict.SOURCES
        + weak.SOURCES
        + (
            "window_weak",
            "weak_directions_compare",
            "scale_base_weak",
            "capacity_weak",
            "architecture_fit",
            "architecture_weak",
        )
    )
)
VARIANTS = ("attention", "timescale")


def training_proof(meta, train):
    variant = meta["variant"]
    verify(variant in VARIANTS, "only attention and timescale are eligible for weak-direction evaluation")
    verify(
        meta["network"] == architecture_predict.config(variant)
        and meta["parameters"] == architecture_predict.COUNTS[variant],
        "architecture network identity",
    )
    proof = (
        capacity_weak.core_proof(meta, train)
        if meta["task"] == "core29"
        else scale_base_weak.training_proof(meta, train)
    )
    return dict(**proof, variant=variant, network_parameters=meta["parameters"])


def fit_proof(root, fit, train, physics):
    from . import architecture_fit

    meta = architecture_fit.verify_fit(root, fit, pre=False)
    verify(meta["physics"] == physics, "physical tree")
    proof = training_proof(meta, train)
    ck = shared_assess.provenance(fit, proof["completed"], meta["roster"])
    source = scripts(architecture_predict.SOURCES)
    strict = shared_assess.fingerprint("architecture_strict", ck, physics, source)
    signed = shared_assess.fingerprint("architecture_signed", ck, physics, source)
    shared_assess.guard("train", strict, None)
    shared_assess.guard("train", signed, None)
    return proof, strict, signed


def candidate_name(proof):
    return proof["variant"] + "_" + scale_base_weak.candidate_name(proof)


def run(args):
    wall, cpu = perf_counter(), process_time()
    proc, ident = window_weak.setup(args)
    compact, directions, train, entries, input_proof = scale_base_weak.inputs(args.root)
    record = dict(
        **identity(args),
        format=1,
        runtime=ident,
        source=scripts(SOURCES),
        plan=sha(PLAN.read_bytes()),
        weak_plan=sha(weak.PLAN.read_bytes()),
        inputs=input_proof,
        roster=train,
        parameters=PARAMS,
        channels=OBS,
        arms=list(independent_response.ARM_NAMES),
        sites={},
        builds={},
    )
    verify(Path(record["module"]).resolve() == Path("jax_orchidee/__init__.py").resolve(), "research checkout")
    proof, strict, signed = fit_proof(args.root, args.fit, train, record["physics"])
    predictors = architecture_predict.predictors(args.fit, strict["fit"], record["builds"])
    record.update(
        name=candidate_name(proof),
        task=proof["task"],
        mode=proof["mode"],
        variant=proof["variant"],
        training=proof,
        candidate=strict,
        signed_candidate=signed,
        fit_path=str(args.fit.resolve()),
    )
    args.output.mkdir(parents=True, exist_ok=False)
    write(args.output / "run.json", record)

    for entry, row in entries:
        record["sites"][row["site"]] = window_weak.record_site(
            args, record, compact, directions, entry, row, predictors, ident
        )
        record.update(
            cpu_s=process_time() - cpu, wall_s=perf_counter() - wall, peak_mib=proc.memory_info().peak_wset / 2**20
        )
        verify(record["peak_mib"] < 2048, "2 GiB")
        write(args.output / "run.json", record)
    verify(fit_proof(args.root, args.fit, train, record["physics"]) == (proof, strict, signed), "training changed")
    verify(scale_base_weak.inputs(args.root)[2:] == (train, entries, input_proof), "weak inputs changed")
    verify(
        record["source"] == scripts(SOURCES)
        and record["plan"] == sha(PLAN.read_bytes())
        and record["weak_plan"] == sha(weak.PLAN.read_bytes()),
        "weak evaluator changed",
    )
    record["summary"] = weak.execution_summary(record["sites"])
    record.update(
        cpu_s=process_time() - cpu, wall_s=perf_counter() - wall, peak_mib=proc.memory_info().peak_wset / 2**20
    )
    write(args.output / "run.json", record)
    write(args.output / "complete.json", dict(run=sha((args.output / "run.json").read_bytes()), group="train"))
    return record


def readback(root, folder):
    """Authenticate and recompute a sealed evaluation under the caller's CPU/x64 runtime."""
    root, folder = Path(root), Path(folder)
    record, digest = weak.complete_report(folder)
    verify(
        record["format"] == 1
        and record["source"] == scripts(SOURCES)
        and record["plan"] == sha(PLAN.read_bytes())
        and record["weak_plan"] == sha(weak.PLAN.read_bytes())
        and record["parameters"] == list(PARAMS)
        and record["channels"] == list(OBS)
        and record["arms"] == list(independent_response.ARM_NAMES),
        "architecture weak evaluator identity",
    )
    _, _, train, entries, input_proof = scale_base_weak.inputs(root)
    window_weak.check_scope(record, train, entries, input_proof)
    proof, strict, signed = fit_proof(root, Path(record["fit_path"]), train, record["physics"])
    verify(
        record["name"] == candidate_name(proof)
        and record["task"] == proof["task"]
        and record["mode"] == proof["mode"]
        and record["variant"] == proof["variant"]
        and record["training"] == proof
        and record["candidate"] == strict
        and record["signed_candidate"] == signed,
        "architecture weak model identity",
    )
    verify(weak.execution_summary(record["sites"]) == record["summary"], "weak completeness summary readback")
    physical = comparison.readback(folder, record)
    verify(weak.complete_report(folder)[1] == digest, "weak report changed during readback")
    return record, digest, physical


def parser():
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "cache", "fit", "output"):
        cli.add_argument("--" + name, type=Path, required=True)
    cli.add_argument("--cpu", type=int, default=10)
    return cli.parse_args()


if __name__ == "__main__":
    run(parser())
