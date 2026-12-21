"""B13a. Authenticate the captured nodes and rederive the archived root and water diagnostics."""

import argparse
import csv
import os
from collections import Counter
from pathlib import Path
from time import perf_counter, process_time

ENV = dict(
    PJRT_NPROC="1",
    JAX_PLATFORMS="cpu",
    JAX_ENABLE_X64="1",
    OMP_NUM_THREADS="1",
    OPENBLAS_NUM_THREADS="1",
    MKL_NUM_THREADS="1",
)


def options():
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "cache", "output"):
        cli.add_argument("--" + k, required=True, type=Path)
    cli.add_argument("--cpu", required=True, type=int)
    cli.add_argument("--pilot", action="store_true")
    return cli.parse_args()


if __name__ == "__main__":
    import psutil

    cli = options()
    os.environ.update(ENV)
    psutil.Process().cpu_affinity([cli.cpu])


# ruff: noqa: E402
import jax
import jax.numpy as jnp
import numpy as np

from . import bridge_nodes_capture as cap
from . import bridge_nodes_diagnostics as diag
from . import bridge_water_balance as wb
from . import root_replay
from .bridge_budget_report import layer_integral
from .compact_audit import read_json, sha
from .delivery_capture import verify
from .fit_horizon import write
from .fit_water import identity, scripts
from .memory_inputs import runtime

arc = cap.arc
BASE = cap.BASE
WATER = "8dfb986da6ce310e60da2d2dba244054fc7cb9651dc70d910754ed5bccf55055"
SOURCES = tuple(
    dict.fromkeys(
        (
            *cap.SOURCES,
            *wb.SOURCES,
            "root_replay",
            "bridge_nodes_diagnostics",
            "bridge_budget_report",
            "bridge_nodes_archive",
        )
    )
)
SHARDS = ("pilot", *cap.SHARDS)
WINDOWS = dict(early=slice(None, arc.TRAIN_DAYS), late=slice(arc.TRAIN_DAYS, None))
CHECKS = ("profile", "roots", "h", "growth")
SWITCHES = ("profile_pos", "profile_full", "roots_pos", "h_pos", "h_gate", "growth_pos")
CLOSURES = ("live_gC", "npp_gC", "soil", "canopy", "evaporation", "energy")


def scan(mc, dz, initial_roots, annual):
    """Use the same single-day shape as a coupled daily predictor."""

    def daily(previous, inputs):
        nodes, year = inputs
        wet = diag.profile(nodes, dz)
        roots = jnp.where(year, initial_roots, previous)
        end, h, growth = root_replay.day(roots, wet)
        return end, diag.Replay(wet, end, h, growth)

    return jax.lax.scan(daily, initial_roots, (mc, annual))[1]


def compare(values, ref):
    fields = {}
    for name in CHECKS:
        a, b = getattr(values, name), ref[name]
        verify(a.shape == b.shape and a.dtype == b.dtype == np.float64, (name, "reference"))
        fields[name] = float(np.max(np.abs(a - b)))
        fields[name + "_pos"] = int(np.count_nonzero((a > 0) != (b > 0)))
        if name != "roots":
            fields[name + "_full"] = int(np.count_nonzero((a == 1) != (b == 1)))
        if name == "h":
            fields["h_gate"] = int(np.count_nonzero((a > 1e-8) != (b > 1e-8)))
    return fields


def valid(entry):
    return all(entry[k] <= cap.ATOL for k in CHECKS) and not any(entry[k] for k in SWITCHES)


def histograms(mc, dz, profile):
    """Compute layer statistics independently. Use saved strict gates for membership."""
    widths = (dz + np.r_[dz[1:], 0.0]) / 2
    theta = layer_integral(mc, dz) / widths
    counts = dict(
        node_under=mc < 0.057,
        node_equal=mc == 0.057,
        node_near=(mc > 0.057) & (mc <= 0.057 + 1.0e-8),
        layer_at_or_below=theta <= 0.057,
        layer_near=np.abs(theta - 0.057) <= 1.0e-8,
        layer_near_full=np.abs(theta - 0.0682) <= 1.0e-8,
        layer_near_growth=np.abs(theta - 0.071) <= 1.0e-8,
        dry=profile == 0,
        limited=(profile > 0) & (profile < root_replay.PCENT),
        sufficient=profile >= root_replay.PCENT,
        clipped=profile == 1,
        close_positive=(profile > 0) & (profile <= 1.0e-8),
        inactive_at_wilt=(profile == 0) & (theta > 0.057),
        active_at_wilt=(profile > 0) & (theta <= 0.057),
    )
    return {k: v.sum(axis=(0, 1), dtype=np.int64) for k, v in counts.items()}


def sources(root, pilot):
    archive, a = arc.sealed(root / arc.BASE / "archive")
    balance, w = wb.sealed(root / wb.BASE)
    verify(
        a == cap.ARCHIVE == balance["b8"]["run"]
        and w == WATER
        and archive["sites"] == balance["sites"]
        and archive["runtime"] == balance["runtime"],
        "B13a B8 inputs",
    )
    records, digests = {}, {}
    for group in SHARDS[:1] if pilot else SHARDS:
        location = root / BASE / ("pilot" if group == "pilot" else f"capture/{group}")
        r, digest = cap.sealed(location, group, archive)
        verify(r["pilot"] == digests.get("pilot"), "B13a pilot identity")
        records[group] = r
        digests[group] = digest
    return archive, balance, records, digests


def roster(archive, pilot):
    if pilot:
        return [(archive["sites"].index(cap.PILOT), arc.ARMS.index("base"), cap.PILOT, "base", "pilot")]
    return [(i, j, s, a, str(i % 3)) for i, s in enumerate(archive["sites"]) for j, a in enumerate(arc.ARMS)]


def check_entry(proof, old):
    verify(
        proof["checks"]["fields"] == 54
        and proof["zero_days"] == old["zero_days"]
        and proof["last_clock"] == arc.CLOCK + arc.DAYS * 48
        and set(proof["closure"]) == set(CLOSURES)
        and all(0 <= v < (1e-7 if k == "energy" else 1e-8) for k, v in proof["closure"].items())
        and np.isfinite(proof["min_soil_K"]),
        "physical closure or clock",
    )


def audit(root, source, soil, balance, spec, functions, totals, repeat):
    i, j, s, a, shard = spec
    proof = source[shard]["receipts"][s + "/" + a]
    folder = root / BASE / ("pilot" if shard == "pilot" else "capture/" + shard)
    mc = cap.load(folder / proof["nodes"]["file"], proof["nodes"])
    stats = cap.node_checks(mc, mc[:, -1])
    verify(all(proof[k] == value for k, value in stats.items()), "B13a reloaded node values")
    terminal = float(np.max(abs(mc[:, -1] - soil["mc"][i, j])))
    verify(terminal <= cap.ATOL, "B13a daily boundary")
    if proof["pilot_repeated"]:
        np.testing.assert_array_equal(mc, repeat)
    record = balance["receipts"][s]
    verify(
        proof["case"] == record["case"]
        and proof["report"] == record["report"]
        and proof["label"] == record["reference"][a],
        "B13a grid origin",
    )
    dz = np.asarray(record["dz"])
    np.testing.assert_allclose((dz + np.r_[dz[1:], 0.0]) / 2, record["thickness"], rtol=0, atol=1e-12)
    annual = np.arange(len(mc)) % 365 == 0
    np.testing.assert_array_equal(annual, soil["plant"][i, j, :, -1])
    reference = {k: soil[k][i, j] for k in CHECKS}
    args = mc, dz, soil["reset"][i], annual
    summaries = {}
    for key, fn in functions.items():
        out = jax.device_get(fn(*args))
        summaries[key] = compare(out, reference)
        del out
    for window, idx in WINDOWS.items():
        hist = histograms(mc[idx], dz, reference["profile"][idx])
        for layer in range(11):
            totals[window, layer].update({k: int(x[layer]) for k, x in hist.items()})
            totals[window, layer]["n"] += len(mc[idx]) * 48
    return dict(
        site=s,
        arm=a,
        shard=shard,
        terminal=terminal,
        **stats,
        original=proof["checks"]["maximum"],
        coldest_K=proof["min_soil_K"],
        **proof["closure"],
        **{k + "_" + name: value for k, entry in summaries.items() for name, value in entry.items()},
    ), summaries


def save_table(folder, name, rows):
    path = folder / f"BRIDGE_NODES_{name}.tsv"
    with path.open("x", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    return dict(file=path.name, sha=sha(path), rows=len(rows), bytes=path.stat().st_size)


def summary(rows):
    return dict(
        entries=len(rows),
        half_hours=len(rows) * arc.DAYS * 48,
        exact=sum(r["original"] == 0 for r in rows),
        min_K=min(r["coldest_K"] for r in rows),
        minimum=min(r["minimum"] for r in rows),
        maximum=max(r["maximum"] for r in rows),
        **{k: sum(r[k] for r in rows) for k in ("under", "mixed", "incompatible", "saturated_above")},
        maxima={
            k: max(r[k] for r in rows)
            for k in (
                "original",
                "terminal",
                *CLOSURES,
                *[p + "_" + name for p in ("batch", "scan") for name in CHECKS],
            )
        },
        switches={
            k: sum(r[k] for r in rows)
            for k in rows[0]
            if k.startswith(("batch_", "scan_")) and k.split("_", 1)[1] not in CHECKS
        },
    )


def cost(records):
    return [
        dict(
            group=shard,
            cpu=r["cpu"],
            arms=len(r["receipts"]),
            cpu_s=r["cpu_s"],
            wall_s=r["wall_s"],
            model_s=sum(x["execution"]["cpu_s"] for x in r["receipts"].values()),
            peak_mib=r["peak_mib"],
            private_mib=r["peak_commit_mib"],
            bytes=sum(x["nodes"]["bytes"] for x in r["receipts"].values()),
        )
        for shard, r in records.items()
    ]


def sealed(root, pilot=False):
    folder = root / BASE / ("check" if pilot else "archive")
    marker = read_json(folder / "complete.json")
    r = read_json(folder / "run.json", marker["run"])
    archive, _, records, digests = sources(root, pilot)
    n = len(roster(archive, pilot))
    verify(
        marker == dict(run=marker["run"], arms=n)
        and r["source"] == scripts(SOURCES)
        and r["environment"] == ENV
        and r["protocol"] == cap.PROTOCOL
        and r["archive"] == cap.ARCHIVE
        and r["water"] == WATER
        and r["physics"] == arc.trace.replay.PHYSICS
        and r["runtime"] == archive["runtime"]
        and r["sites"] == archive["sites"]
        and r["arms"] == list(arc.ARMS)
        and r["captures"] == digests
        and r["pilot"] == pilot
        and r["summary"]["entries"] == n
        and set(r["files"]) == {"ENTRIES", "LAYERS", "CAPTURE_COST"}
        and not (folder / "failure.json").exists(),
        "B13a diagnostics seal",
    )
    for k, x in r["files"].items():
        file = folder / f"BRIDGE_NODES_{k}.tsv"
        verify(x["file"] == file.name and file.stat().st_size == x["bytes"] and sha(file) == x["sha"], "B13a table")
    if not pilot:
        verify(sealed(root, True)[1] == r["pilot_check"], "B13a repeated check")
    return r, marker["run"], records


def arrays(root, receipt, records):
    """Read-only maps by (site index, arm index) without a second multi-GiB copy."""
    verify(not receipt["pilot"] and receipt["summary"]["entries"] == 290, "full B13a archive only")
    opened = {}
    try:
        for i, j, s, a, shard in roster(receipt, False):
            proof = records[shard]["receipts"][s + "/" + a]["nodes"]
            verify(proof["file"] == f"{s}-{a}.npy", "B13a entry identity")
            mc = cap.load(root / BASE / "capture" / shard / proof["file"], proof, mmap=True)
            verify(not mc.flags.writeable, "B13a read only")
            opened[i, j] = mc
    except BaseException:
        for value in opened.values():
            arc.close_mapping(value)
        raise
    return opened


def run(args):
    c, t = process_time(), perf_counter()
    proc, ident = runtime(args)
    ids = identity(args)
    arc.trace.batch_parents.check_runtime(args, ids)
    root, folder, pilot = args.root, args.output, args.pilot
    ar, water, records, digests = sources(root, pilot)
    verify(
        folder.resolve() == (root / BASE / ("check" if pilot else "archive")).resolve()
        and ident == ar["runtime"]
        and all(os.getenv(k) == v for k, v in ENV.items()),
        "B13a audit inputs",
    )
    prior = None if pilot else sealed(root, True)[1]
    row = records["pilot"]["receipts"][cap.PILOT + "/base"]["nodes"]
    repeat = cap.load(root / BASE / "pilot" / row["file"], row)
    report = dict(
        **ids,
        runtime=ident,
        environment=ENV,
        source=scripts(SOURCES),
        archive=cap.ARCHIVE,
        water=WATER,
        protocol=cap.PROTOCOL,
        sites=ar["sites"],
        arms=list(arc.ARMS),
        captures=digests,
        pilot=pilot,
        pilot_check=prior,
    )
    rows = []
    totals = {(w, k): Counter() for w in WINDOWS for k in range(11)}
    functions = dict(batch=jax.jit(diag.replay), scan=jax.jit(scan))
    current = None
    soil = arc.arrays(root / arc.BASE / "archive", ar)
    folder.mkdir(exist_ok=False, parents=True)

    def measure():
        m = proc.memory_info()
        report.update(
            cpu_s=process_time() - c,
            wall_s=perf_counter() - t,
            peak_mib=m.peak_wset / 2**20,
            private_mib=m.peak_pagefile / 2**20,
        )

    try:
        for spec in roster(ar, pilot):
            _, _, s, a, shard = spec
            current = s + "/" + a
            proof = records[shard]["receipts"][current]
            check_entry(proof, ar["receipts"][s]["arms"][a])
            record, diagnostics = audit(root, records, soil, water, spec, functions, totals, repeat)
            rows.append(record)
            verify(all(valid(v) for v in diagnostics.values()), (current, "B13a replay mismatch", diagnostics))
            if len(rows) % 10 == 0 or pilot:
                measure()
                print(len(rows), current, round(report["cpu_s"], 2), round(report["private_mib"]), flush=True)
        layers = [dict(window=w, layer=k + 1, **v) for (w, k), v in totals.items()]
        for x in layers:
            verify(
                x["dry"] + x["limited"] + x["sufficient"] == x["n"]
                and x["clipped"] <= x["sufficient"]
                and x["n"]
                == len(rows) * 48 * (arc.TRAIN_DAYS if x["window"] == "early" else arc.DAYS - arc.TRAIN_DAYS),
                "B13a layer counts",
            )
        report["summary"] = summary(rows)
        report["files"] = {
            k: save_table(folder, k, items)
            for k, items in (("ENTRIES", rows), ("LAYERS", layers), ("CAPTURE_COST", cost(records)))
        }
        verify(
            report["source"] == scripts(SOURCES)
            and sources(root, pilot)[-1] == digests
            and proc.cpu_affinity() == [args.cpu],
            "B13a changed during check",
        )
        measure()
        write(folder / "run.json", report)
        write(folder / "complete.json", dict(run=sha(folder / "run.json"), arms=len(rows)))
        print("complete", sealed(root, pilot)[1], report["cpu_s"], report["private_mib"], report["summary"], flush=True)
    except Exception as err:
        measure()
        write(folder / "failure.json", dict(current=current, reason=repr(err), rows=rows, **report))
        raise
    finally:
        for v in soil.values():
            arc.close_mapping(v)


if __name__ == "__main__":
    run(cli)
