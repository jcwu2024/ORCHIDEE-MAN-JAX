"""Reopen the two forecast cohorts and check each daily archive against its weights."""

import argparse
from pathlib import Path
from time import perf_counter, process_time

from . import batch_assess as assess
from . import batch_fit as fit
from . import batch_parents as parents
from . import seed_summary as repeat
from . import shared_assess, weak_directions, window_assess, window_fit, window_review
from .compact_audit import sha
from .delivery_capture import verify
from .fit_horizon import write
from .fit_water import identity, scripts
from .memory_inputs import runtime

REFERENCE = "76fe2236ba9b0d2acd70e14bd92808765861e41edda09896cb04e02e80294a0c"
SOURCES = tuple(dict.fromkeys(repeat.SOURCES + assess.SOURCES + fit.SOURCES + ("batch_review",)))
KINDS = ("validation", "long")
GRID = tuple(
    (family, task, seed, mode)
    for family, task, seed in parents.GRID
    for mode in ("short", "more", "extended")
    if mode != "extended" or task == "expanded"
)


def suffix(key):
    verify(key in GRID, "unregistered case")
    family, task, seed, mode = key
    return Path(mode, task, family, str(seed))


def historical(key):
    return key[3] == "short" or (key[3] == "extended" and key[2] == 17)


def anchors(root, ident):
    """Verify the published six-year proof and the earlier seed-17 long reports."""
    old, digest = weak_directions.complete_report(root / repeat.fit.BASE / "summary")
    verify(digest == parents.REFERENCE and old["runtime"] == ident and old["scope"] == "all", "original short summary")
    summary, digest = weak_directions.complete_report(root / window_fit.BASE / "network_comparison_2add5858/summary")
    verify(digest == REFERENCE and summary["runtime"] == ident, "original long summary")
    reports, _, receipts = repeat.original.load_all(root, ident)
    verify(summary["proof"] == receipts, "different earlier results")
    expected = {}
    for family, report in reports.items():
        prefix = ("" if family == "m48" else family + "_") + "expanded_extended_"
        expected[family] = {kind: report["resources"][prefix + kind]["report"] for kind in ("fit", *KINDS)}
        verify(expected[family]["fit"] == parents.LONG_REFERENCE[family], "earlier extended checkpoint")
    return old["proof"], expected


def locate(root, key):
    rel = suffix(key)
    family, task, seed, mode = key
    if historical(key):
        return parents.archived(root, family, task, seed, extended=(mode == "extended"))[0]
    return {name: root / fit.BASE / name / rel for name in ("fit", *KINDS)}


def verify_pair(records, ck, fit_path, ident, key):
    """A valid daily result attached to the wrong seed, history or mode is unusable."""
    family, task, seed, mode = key
    for kind in KINDS:
        r = records[kind]
        verify(
            r["fit"] == ck
            and Path(r["fit_path"]).resolve() == fit_path.resolve()
            and r["runtime"] == ident
            and r["mode"] == mode
            and r["physics"] == parents.replay.PHYSICS
            and r["precision"] == "float64"
            and r["backend"] == "cpu"
            and r.get("variant", family) == family
            and r.get("task", task) == task
            and r.get("seed", seed) == seed
            and r.get("kind", kind) == kind,
            "different assessment, checkpoint or environment",
        )


def recorded(root, paths, key, ident, old, extended):
    family, task, seed, mode = key
    reports, proof, successful = {}, {}, {}
    for kind in KINDS:
        folder = paths[kind]
        if historical(key):
            r, digest = weak_directions.complete_report(folder)
            target = old[str(folder)] if mode == "short" else extended[family][kind]
            verify(digest == target, "changed archived evaluation")
            if kind == "validation":
                prior = {}
                if key == ("m48", "core29", 17, "short"):
                    prior = window_assess.historical_reports(root / window_fit.BASE, r["roster"], r["physics"], mode)
                n = window_review.check_validation(root, folder, r, ident, prior)
            else:
                n = window_review.check_long(root, folder, r, ident)
        else:
            r, digest, n = assess.readback(root, folder, ident)
        reports[kind] = r
        proof[kind] = digest
        successful[kind] = n
    return reports, proof, successful


def inspect(root, key, ident, baseline):
    family, task, seed, mode = key
    paths = locate(root, key)
    training, actual = weak_directions.complete_report(paths["fit"])
    if historical(key):
        target = baseline[0][str(paths["fit"])] if mode == "short" else baseline[1][family]["fit"]
        verify(actual == target, "different earlier training report")
    reports, proof, successful = recorded(root, paths, key, ident, *baseline)
    ck = shared_assess.provenance(paths["fit"], training["completed"], training["roster"])
    verify(
        ck["report"] == actual
        and training["mode"] == mode
        and training["contract"]["seed"] == seed
        and training["runtime"] == ident,
        "fit, seed or identity",
    )
    verify_pair(reports, ck, paths["fit"], ident, key)
    fit.check_files(paths["fit"], training)
    parents.restore(paths["fit"], training, training["completed"])
    proof["fit"] = actual
    for name, digest in proof.items():
        verify(sha(paths[name] / "run.json") == digest, "report changed during review")
    return dict(
        receipts=proof,
        checkpoint=ck,
        successful=successful,
        completed=training["completed"],
        examples=sum(len(r["examples"]) for r in training["history"]),
        development={k: reports["validation"]["summary"][k]["status"] for k in window_assess.BACKENDS},
        temporal=reports["long"]["summary"]["site_status"],
    )


def readback(root, folder, key, ident):
    path = folder / suffix(key)
    receipt, digest = weak_directions.complete_report(path)
    verify(
        receipt["key"] == list(key)
        and receipt["protocol"] == assess.protocol_digest()
        and receipt["runtime"] == ident
        and receipt["source"] == scripts(SOURCES)
        and receipt["physics"] == parents.replay.PHYSICS
        and set(receipt["receipts"]) == {"fit", *KINDS},
        "invalid review record",
    )
    paths = locate(root, key)
    raw = {}
    for label, expected in receipt["receipts"].items():
        raw[label], current = weak_directions.complete_report(paths[label])
        verify(current == expected, "reviewed report already changed")
    meta = raw["fit"]
    ck = shared_assess.provenance(paths["fit"], meta["completed"], meta["roster"])
    verify(
        ck == receipt["checkpoint"]
        and sha(paths["fit"] / meta["checkpoints"][str(ck["step"])]["file"]) == ck["weights"],
        "changed reviewed weights",
    )
    verify_pair(raw, ck, paths["fit"], ident, key)
    return paths, raw, receipt, digest


def run(args):
    proc, ident = runtime(args)
    ids = identity(args)
    parents.check_runtime(args, ids)
    source = scripts(SOURCES)
    protocol = assess.protocol_digest()
    tags = {suffix(k).as_posix(): k for k in GRID}
    verify(len(set(args.cases)) == len(args.cases) and set(args.cases) <= tags.keys(), "unknown or duplicate case")
    baseline = anchors(args.root, ident)
    for tag in args.cases:
        key = tags[tag]
        dest = args.output / suffix(key)
        verify(not dest.exists(), "existing review")
        start, cpu = perf_counter(), process_time()
        proof = inspect(args.root, key, ident, baseline)
        verify(source == scripts(SOURCES) and protocol == assess.protocol_digest(), "review source changed")
        record = dict(
            **ids,
            key=key,
            protocol=protocol,
            source=source,
            runtime=ident,
            cpu_s=process_time() - cpu,
            wall_s=perf_counter() - start,
            peak_mib=proc.memory_info().peak_wset / 2**20,
            **proof,
        )
        dest.mkdir(exist_ok=False, parents=True)
        write(dest / "run.json", record)
        write(dest / "complete.json", dict(run=sha(dest / "run.json")))
        print(tag, "verified", record["successful"], round(record["wall_s"], 2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "output", "cache"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--cpu", type=int, required=True)
    parser.add_argument("--cases", nargs="+", required=True)
    run(parser.parse_args())
