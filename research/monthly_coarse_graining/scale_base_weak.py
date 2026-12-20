"""The original seven training-site weak directions for the 58-site fixed-network fits."""

import argparse
from pathlib import Path
from time import perf_counter, process_time
from types import SimpleNamespace

from . import independent_response, rooted_assess, shared_assess, signed_audit, window_weak
from . import weak_directions as weak
from . import weak_directions_compare as comparison
from .compact_run import OBS, PARAMS
from .delivery_capture import sha, verify
from .fit_horizon import write
from .fit_water import identity, scripts

PLAN = Path(__file__).with_name("SCALE_BASE_PROTOCOL.md")
SOURCES = tuple(
    dict.fromkeys(weak.SOURCES + ("window_weak", "weak_directions_compare", "scale_base_fit", "scale_base_weak"))
)
TASKS = {("expanded", "short"): (1450, 10), ("expanded", "extended"): (1450, 10), ("matched", "short"): (730, 5)}


def inputs(root):
    return window_weak.inputs(SimpleNamespace(root=Path(root), compact=None, directions=None))


def training_proof(meta, train):
    task, mode = meta["task"], meta["mode"]
    verify((task, mode) in TASKS, "58-site task and mode")
    steps, epochs = TASKS[task, mode]
    verify(
        meta["completed"] == steps and meta["epochs"] == epochs and meta["arms"] == list(weak.FIT_ARMS),
        "joint budget or training arms",
    )
    roster = meta["roster"]
    rows = roster["rows"]
    sites = {row["site"] for row in rows}
    admitted = {row["site"] for row in rows if row["status"] == "admitted"}
    evaluation = {row["site"] for row in train["rows"] if row["status"] == "admitted"}
    verify(
        roster["group"] == "train"
        and train["group"] == "train"
        and train["prefix"] == 8
        and len(train["rows"]) == 8
        and len(sites) == len(rows)
        and len(admitted) == 58
        and len(evaluation) == 7
        and evaluation <= admitted,
        "58-site cohort must contain the original seven eligible training sites",
    )
    years = meta["contract"]["years"]
    long_count = 8 if mode == "extended" else 0
    verify(
        admitted == years.keys()
        and set(years.values()) <= {6, 24}
        and sum(value == 24 for value in years.values()) == long_count,
        "58-site training duration roster",
    )
    total = meta["contract"]["total_years"]
    verify(
        total == sum(years.values()) * len(weak.FIT_ARMS) * epochs and meta["days"] == max(years.values()) * 365,
        "training years denominator",
    )
    return dict(
        task=task,
        mode=mode,
        completed=steps,
        epochs=epochs,
        roster=roster,
        arms=meta["arms"],
        starting=meta["starting"],
        network=meta["network"],
        site_years=years,
        total_years=total,
        maximum_days=meta["days"],
        schedule=meta["contract"]["schedule"],
        source=meta["source"],
    )


def fit_proof(root, fit, train, physics):
    """Verify the actual 58-site fit without replacing the separate eight-site diagnostic roster."""
    from . import scale_base_fit

    meta = scale_base_fit.verify_fit(root, fit)
    verify(meta["physics"] == physics, "physical tree")
    proof = training_proof(meta, train)
    ck = shared_assess.provenance(fit, proof["completed"], meta["roster"])
    strict = shared_assess.fingerprint(rooted_assess.Rooted.name, ck, physics, scripts(rooted_assess.Rooted.sources))
    shared_assess.guard("train", strict, None)
    signed = shared_assess.fingerprint("signed_rooted", ck, physics, scripts(signed_audit.SOURCES))
    return proof, strict, signed


def candidate_name(training):
    return training["task"] + "_" + training["mode"]


def run(args):
    wall, cpu = perf_counter(), process_time()
    proc, ident = window_weak.setup(args)
    compact, directions, train, entries, input_proof = inputs(args.root)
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
    rooted = rooted_assess.Rooted(args.fit, strict["fit"])
    predictors = dict(strict=rooted, signed=weak.Signed(rooted, record["builds"]))
    record.update(
        name=candidate_name(proof),
        task=proof["task"],
        mode=proof["mode"],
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
    verify(inputs(args.root)[2:] == (train, entries, input_proof), "weak inputs changed")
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
    """Read back a sealed report under the caller's original CPU/x64 runtime; no prognostic runs."""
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
        "58-site weak evaluator identity",
    )
    _, _, train, entries, input_proof = inputs(root)
    window_weak.check_scope(record, train, entries, input_proof)
    proof, strict, signed = fit_proof(root, Path(record["fit_path"]), train, record["physics"])
    verify(
        record["name"] == candidate_name(proof)
        and record["task"] == proof["task"]
        and record["mode"] == proof["mode"]
        and record["training"] == proof
        and record["candidate"] == strict
        and record["signed_candidate"] == signed,
        "58-site weak model identity",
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
