"""Read the admitted training Teachers back into the existing six-year sample schema.

No network, optimizer, fitted normalizer, independent targets or output-based
sampling. Keep the 32+31 original denominators alongside the subsets.
"""

import argparse
import csv
from pathlib import Path
from time import perf_counter, process_time

import numpy as np

from . import expand_selection as selection
from . import expand_teacher as teacher
from . import shared_data as original
from .compact_audit import sha
from .delivery_capture import verify
from .fit_horizon import write
from .fit_water import identity, scripts
from .memory_inputs import runtime

SOURCES = tuple(dict.fromkeys(teacher.SOURCES + ("daily_boundary", "daily_joint", "shared_data", "scaling_cohort")))
SHAPES = (
    (47,),
    (2190, 48, 13),
    (2190, 48),
    (2190, 8),
    (2190, 48),
    (2190, 48),
    (2190, 48),
    (2190, 48, 11),
    (2190, 48, 11),
    (2190, 11),
    (2190, 11),
)


def groups(core, added):
    """Use the original successful order and the pre-existing static candidate ranks.

    For the equal-count spatial contrast take the first complete additional
    station in each pairable block. Split the ordered blocks by alternating
    positions, with no replacement from outside the first 31 candidates.
    """
    rows = core + added
    blocks = {r["site"]: tuple(r["block"]) for r in rows}
    verify(len(rows) == len(blocks), "duplicate site")
    old = {tuple(r["block"]): r["site"] for r in core}
    verify(len(core) == len(old) and all(r["status"] == "admitted" for r in core), "distinct admitted core blocks")
    eligible = []
    for r in sorted(added, key=lambda v: v["rank"]):
        verify(tuple(r["block"]) in old and r["status"] in teacher.TERMINAL, "unknown block or unfinished row")
        if r["status"] == "admitted":
            eligible.append(r["site"])
    paired = {}
    for s in eligible:
        paired.setdefault(blocks[s], s)
    available = list(paired)[: len(paired) // 2 * 2]
    result = {}

    def add(name, members):
        count = len(members)
        verify(len(set(members)) == count, "repeated station")
        result[name] = dict(
            ordered_sites=members, sites=count, blocks=len({blocks[m] for m in members}), trajectories=count * 5
        )

    for tag in ("A", "B"):
        add("10" + tag, [r["site"] for r in sorted(core, key=lambda v: v["rank"]) if r["small_subset"] == tag])
    add("core29", list(old.values()))
    add("expanded", [*old.values(), *eligible])
    if available:
        add("different_blocks", [old[b] for b in available])
        for i, tag in enumerate(("A", "B")):
            add("dense_" + tag, [s for b in available[i::2] for s in (old[b], paired[b])])
    return result


def read_site(folder, row, ident):
    """Call both historic public training readers and check every real array needed by the sampler."""
    import jax

    verify(tuple(row["arms"]) == teacher.FIT_ARMS, "five ordinary arms")
    case = original.load_case(folder, ident, teacher.PHYSICS, row)
    verify(int(case.state.clock) == 35040, "common C108 restart clock")
    np.testing.assert_array_equal(case.days.end_clock, 35040 + 48 * np.arange(1, 2191))
    schema = None
    for arm in teacher.FIT_ARMS:
        params, z = original.reference(folder, row, case, arm)
        sample = original.fit.sample(case.site, case.state, case.days, z)
        leaves = jax.tree.leaves(sample)
        verify(tuple(attr.shape for attr in leaves) == SHAPES, "ordinary training sample")
        verify(all(np.isfinite(x).all() for x in leaves) and np.isfinite(params).all(), "sample finiteness")
        verify(
            z["obs"].shape == (2190, 6)
            and np.isfinite(z["obs"]).all()
            and np.all(z["carbon.valid"])
            and np.max(np.abs(z["carbon.balance"])) < 1e-8,
            "Teacher carbon readback",
        )
        info = {k: (v.shape, v.dtype.str) for k, v in z.items()}
        verify(not schema or info == schema, "arm schema mismatch")
        schema = info
    return schema


def new_row(panel, r, selected, archived):
    """Derive the same local keys used by shared_data without changing its frozen original selection."""
    report, digest = teacher.validate_site(panel, r, selected)
    verify(dict(**report, receipt_sha256=digest) == archived, "site and expansion receipts disagree")
    site = r["site"]
    row = dict(
        site=site,
        block=r["block"],
        status=report["status"],
        reason=report["reason"],
        rank=r["rank"],
        pool="candidate",
        site_receipt=digest,
        small_subset="",
    )
    if report["status"] == "admitted":
        folder = (panel / report["case"]).parents[1]
        info, proof = teacher.inspect_labels(folder, r, selected)
        row.update(
            receipt=proof,
            case_receipt=info["case_receipt_sha256"],
            case=info["case_sha256"],
            report=info["run_sha256"],
            arms=info["arms"],
            folder=folder.relative_to(panel).as_posix(),
        )
    return row


def roster(root):
    core_folder = root / selection.ORIGINAL
    panel = root / selection.OUTPUT
    _, expected = selection.table(root)
    plan, digest = teacher.load_sealed(panel, "selection")
    verify(
        plan["physics"] == teacher.PHYSICS
        and plan["source"] == scripts(teacher.SOURCES)
        and [r["site"] for r in plan["rows"]] == expected
        and len(expected) == 31,
        "sealed candidate queue",
    )
    pilot, first = teacher.load_sealed(panel, "pilot")
    full, receipt = teacher.load_sealed(panel, "expansion")
    control, _ = teacher.validate_site(panel, plan["control"], digest)
    verify(
        pilot["ready"]
        and pilot["denominator"] == 4
        and full["denominator"] == 31
        and control["status"] == "admitted"
        and full["control"] == pilot["control"] == control["control"]
        and full["selection"] == pilot["selection"] == digest
        and full["pilot"] == first
        and full["rows"][:4] == pilot["rows"]
        and full["counts"]["technical_failed"] == 0,
        "unresolved expansion, control or pilot",
    )
    old = original.roster(core_folder, "train")
    with selection.CANDIDATES.open(encoding="utf-8", newline="") as stream:
        meta = {r["site"]: r for r in csv.DictReader(stream, delimiter="\t") if r["pool"] == "existing"}
    core, unused = [], []
    for r in old["rows"]:
        site = r["site"]
        if r["status"] != "admitted":
            unused.append(r)
            continue
        m = meta[site]
        core.append(
            dict(
                **r,
                block=list(selection.block(site)),
                pool="existing",
                rank=int(m["rank_in_pool"]),
                small_subset=m["small_subset"],
                folder=".",
            )
        )
    added = [new_row(panel, r, digest, a) for r, a in zip(plan["rows"], full["rows"], strict=True)]
    verify(len(old["rows"]) == 32 and len(core) == 29 and len(unused) == 3, "original completed sites")
    sets = groups(core, added)
    verify(sets["10A"]["sites"] == sets["10B"]["sites"] == 10 and sets["expanded"]["blocks"] == 29, "training sets")
    return dict(
        selections=dict(
            original=old["selection"],
            candidates=selection.CANDIDATES_SHA,
            expansion=digest,
            expansion_receipt=receipt,
            pilot_receipt=first,
        ),
        roots=dict(existing=selection.ORIGINAL.as_posix(), candidate=selection.OUTPUT.as_posix()),
        original_failed=unused,
        rows=core + added,
        sets=sets,
    )


def run(args):
    wall, cpu = perf_counter(), process_time()
    proc, ident = runtime(args)
    source = scripts(SOURCES)
    record = roster(args.root)
    schema = None
    for r in record["rows"]:
        if r["status"] != "admitted":
            continue
        directory = args.root / record["roots"][r["pool"]] / r["folder"]
        fields = read_site(directory, r, ident)
        verify(schema is None or fields == schema, "historical and expanded label schemas differ")
        schema = fields
    verify(scripts(SOURCES) == source and roster(args.root) == record, "inputs changed during readback")
    record.update(
        **identity(args),
        runtime=ident,
        source=source,
        labels=schema,
        sample_shapes=SHAPES,
        cpu_s=process_time() - cpu,
        wall_s=perf_counter() - wall,
        peak_mib=proc.memory_info().peak_wset / 2**20,
    )
    verify(record["physics"] == teacher.PHYSICS and len(schema) == 54, "registered source and 54 fields")
    out = args.output
    out.mkdir(exist_ok=False, parents=True)
    with (out / "cohorts.tsv").open("w", encoding="utf8", newline="") as stream:
        writer = csv.writer(stream, delimiter="\t", lineterminator="\n")
        writer.writerow(["group", "index", "site", "pool", "block_lon", "block_lat"])
        lookup = {r["site"]: r for r in record["rows"]}
        for name, value in record["sets"].items():
            writer.writerows(
                (name, i, s, lookup[s]["pool"], *lookup[s]["block"]) for i, s in enumerate(value["ordered_sites"], 1)
            )
            print(name, value["sites"], value["blocks"], value["trajectories"], flush=True)
    write(out / "run.json", record)
    write(out / "complete.json", dict(run=sha(out / "run.json"), cohorts=sha(out / "cohorts.tsv")))
    print("read back", len(schema), "label fields", record["cpu_s"], "CPU seconds", flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "cache", "output"):
        cli.add_argument("--" + key, required=True, type=Path)
    cli.add_argument("--cpu", type=int, default=12)
    run(cli.parse_args())
