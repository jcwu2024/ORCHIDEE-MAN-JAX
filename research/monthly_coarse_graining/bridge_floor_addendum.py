"""Recover only the missing C3 inlet supply from the frozen B6b predictions."""

import argparse
import os
from pathlib import Path
from time import perf_counter, process_time

import numpy as np

from . import bridge_floor as floor
from . import bridge_swap as b
from . import bridge_trace, shared_data
from . import compact_package as package
from .compact_audit import read_json
from .delivery_capture import sha, verify
from .fit_horizon import write
from .fit_water import identity, scripts
from .memory_inputs import runtime

SOURCES = floor.SOURCES + ("bridge_floor_addendum",)
FLOOR_RUNS = {
    43: "2322115ff816526b9c58667ff8ef77de65ad6505402df8a36eeaf894ba75fc5a",
    71: "866a6378f84c6e4d332d3f4ce91651021f63ed11d8dbbd9971c32c3b98be8366",
}


def floor_receipt(folder, seed, ident, checkpoint, dataset):
    seal = read_json(folder / "complete.json")
    r = read_json(folder / "run.json", seal["run"])
    verify(
        seal["run"] == FLOOR_RUNS[seed]
        and seal["sites"] == 58
        and r["seed"] == seed
        and r["source"] == scripts(floor.SOURCES)
        and r["protocol"] == floor.PLAN_SHA
        and r["runtime"] == ident
        and r["checkpoint"] == checkpoint
        and r["selection"] == dataset.evidence
        and r["physics"] == b.training_replay.PHYSICS
        and r["arms"] == list(b.ARMS)
        and r["sites"] == list(r["results"])
        and set(r["sites"]) == set(dataset.rows)
        and all(v["status"] == "ok" for v in r["results"].values()),
        "frozen B6b identity",
    )
    return r, seal["run"]


def compare_prediction(archive, arm, pred, terminal):
    prefix = f"floor.{arm}."
    reference = {k[len(prefix) :]: v for k, v in archive.items() if k.startswith(prefix)}
    actual = {k: pred[k] for k in ("obs", "qsurf", "gpp", "active")}
    actual.update(terminal)
    verify(set(reference) == set(actual), "complete stored prediction schema")
    checks = {k: b.compare(reference[k], v) for k, v in actual.items()}
    return dict(
        fields=checks,
        count=sum(x["count"] for x in checks.values()),
        exact=sum(x["exact"] for x in checks.values()),
        mismatch=sum(x["mismatch"] for x in checks.values()),
        max_abs=max(x["max_abs"] for x in checks.values()),
        exact_hashes=sum(x["actual_sha"] == x["reference_sha"] for x in checks.values()),
    )


def recover_site(case, source, archive, compiler, p, norm, proc):
    np.testing.assert_array_equal(archive["clock"], case.days.end_clock)
    np.testing.assert_array_equal(archive["qair"], case.days.air.qair)
    qair = np.asarray(case.days.air.qair)
    proofs, supply = {}, {}
    for arm in b.ARMS:
        params = case.params * np.asarray(shared_data.ARMS[arm])
        old = source["arms"][arm]
        verify(old["status"] == "ok", "old floor arm")
        np.testing.assert_array_equal(params, old["params"])
        pred, terminal, audit = bridge_trace.autonomous(compiler, case, params, p, norm, check=False)
        proof = compare_prediction(archive, arm, pred, terminal)
        verify(proof["mismatch"] == 0, ("floor replay mismatch", arm, proof))
        lower = floor.floor_check(pred["qsurf"], terminal["column.qsurf"], qair, case.state.fast.qsurf)
        verify(lower == old["lower"] and lower["negative"] == 0, "B6b floor proof")
        h = np.asarray(pred["humrel"])
        verify(
            h.shape == (2190, 48)
            and h.dtype == np.float64
            and np.isfinite(h).all()
            and np.all(h >= 0)
            and np.all(h <= 1 + 1e-12),
            "inlet supply shape or domain",
        )
        np.testing.assert_array_equal(h[0, 0], case.state.fast.humrel)
        supply[arm] = h
        proofs[arm] = dict(**proof, supply_sha=b.digest_array(h), lower=lower, audit=audit)
        verify(proc.memory_info().peak_wset < 1.5 * 2**30, "1.5 GiB ceiling")
    return supply, proofs


def sealed(folder, seed):
    folder = Path(folder)
    seal = read_json(folder / "complete.json")
    r = read_json(folder / "run.json", seal["run"])
    verify(
        seal["sites"] == 58
        and r["source"] == scripts(SOURCES)
        and r["protocol"] == floor.PLAN_SHA
        and r["seed"] == seed
        and r["physics"] == b.training_replay.PHYSICS
        and r["floor"] == FLOOR_RUNS[seed]
        and r["checkpoint"]["report"] == bridge_trace.REPORTS["extended", seed]
        and r["arms"] == list(b.ARMS)
        and len(r["receipts"]) == 58
        and list(r["receipts"]) == list(r["checks"]) == r["sites"]
        and r["peak_mib"] < 1.5 * 1024
        and all(
            tuple(v) == b.ARMS and all(a["mismatch"] == 0 and a["max_abs"] <= b.ATOL for a in v.values())
            for v in r["checks"].values()
        ),
        "sealed supply addendum",
    )
    return r, seal["run"]


def run(args):
    start, cpu = perf_counter(), process_time()
    proc, ident = runtime(args)
    ids = identity(args)
    verify(
        args.cpu == {43: 12, 71: 18}[args.seed] and all(os.getenv(k) == v for k, v in b.training_replay.ENV.items()),
        "CPU or precision",
    )
    bridge_trace.batch_parents.check_runtime(args, ids)
    verify(sha(floor.PLAN.read_bytes()) == floor.PLAN_SHA, "B6 protocol")
    dataset = bridge_trace.inputs(args.root, ident)
    p, norm, checkpoint = bridge_trace.weights(args.root, ident, dataset, "extended", args.seed)
    original_folder = args.floor / f"seed{args.seed}"
    original, digest = floor_receipt(original_folder, args.seed, ident, checkpoint, dataset)
    record = dict(
        **ids,
        runtime=ident,
        source=scripts(SOURCES),
        protocol=floor.PLAN_SHA,
        seed=args.seed,
        checkpoint=checkpoint,
        floor=digest,
        selection=dataset.evidence,
        sites=original["sites"],
        arms=b.ARMS,
        builds={},
        receipts={},
        checks={},
    )
    compiler = floor.Compiler(record["builds"])
    compiler.enabled = True
    args.output.mkdir(parents=True, exist_ok=False)
    for site in original["sites"]:
        case = dataset.case(site, 6)
        _, _, _, row = dataset.paths[(site, 6)]
        source = original["results"][site]
        verify(row == source["source"], "source site identity")
        packet = package.read_npz(original_folder / f"{site}.npz", source["npz_sha"])
        verify(source["array_sha"] == {k: b.digest_array(v) for k, v in packet.items()}, "old floor arrays")
        supply, checks = recover_site(case, source, packet, compiler, p, norm, proc)
        verify(tuple(supply) == b.ARMS, "five supply series")
        target = args.output / f"{site}.npz"
        receipt = package.save_npz(target, supply)
        readback = package.read_npz(target, receipt)
        verify(
            tuple(readback) == b.ARMS
            and all(b.digest_array(readback[arm]) == checks[arm]["supply_sha"] for arm in b.ARMS),
            "supply readback",
        )
        record["receipts"][site] = receipt
        record["checks"][site] = checks
        record.update(
            cpu_s=process_time() - cpu, wall_s=perf_counter() - start, peak_mib=proc.memory_info().peak_wset / 2**20
        )
        verify(record["peak_mib"] < 1.5 * 1024, "resource ceiling")
        write(args.output / "run.json", record)
        print(
            args.seed,
            len(record["receipts"]),
            site,
            max(v["max_abs"] for v in checks.values()),
            record["cpu_s"],
            flush=True,
        )
    verify(record["source"] == scripts(SOURCES) and sha(floor.PLAN.read_bytes()) == floor.PLAN_SHA, "unchanged source")
    write(
        args.output / "complete.json",
        dict(run=sha((args.output / "run.json").read_bytes()), sites=len(record["receipts"])),
    )
    sealed(args.output, args.seed)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "cache", "floor", "output"):
        parser.add_argument("--" + k, type=Path, required=True)
    parser.add_argument("--seed", type=int, choices=b.SEEDS, required=True)
    parser.add_argument("--cpu", type=int, choices=(12, 18), required=True)
    run(parser.parse_args())
