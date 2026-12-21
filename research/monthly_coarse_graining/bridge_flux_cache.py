"""B14b: materialize authenticated half-hour root uptake and daily entering us labels."""

import argparse
import os
from pathlib import Path
from time import perf_counter, process_time

import psutil

ENV = dict(
    PJRT_NPROC="1",
    JAX_PLATFORMS="cpu",
    JAX_ENABLE_X64="1",
    OMP_NUM_THREADS="1",
    OPENBLAS_NUM_THREADS="1",
    MKL_NUM_THREADS="1",
)


def options():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "cache", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--cpu", type=int, required=True)
    return parser.parse_args()


if __name__ == "__main__":
    cli = options()
    os.environ.update(ENV)
    psutil.Process().cpu_affinity([cli.cpu])


# ruff: noqa: E402
import numpy as np

from . import bridge_flux_archive as archive
from . import bridge_soil_archive as soil
from .compact_audit import read_json, sha
from .delivery_capture import verify
from .fit_horizon import write
from .fit_water import identity, scripts
from .memory_inputs import runtime

BASE = archive.BASE
PLAN = Path(__file__).with_name("BRIDGE_FLUX_TRAIN_PROTOCOL.md")
PROTOCOL = "f7e45974d6f3dd4175059f9c80046e5a1a0c7f21fdb3592a6c3f245d122d9f49"
PARENT = "3303d59354bbbc0c7ea1f7a62104e28ebd00164b33d74dcf9096e1ecf86d3ca3"
SOURCES = tuple(dict.fromkeys((*archive.SOURCES, "bridge_flux_cache")))
ARMS = archive.ARMS
N_SITES = soil.N_SITES
DAYS = archive.DAYS
GATE = archive.GATE
ATOL = archive.ATOL
SCHEMA = dict(u=(N_SITES, len(ARMS), DAYS, 48, 11), us=(N_SITES, len(ARMS), DAYS, 11))
CONTINUOUS = ("u_layer", "u_total", "old_h", "us_end", "us_enter", "us_h", "us_year", "u_day", "u_year")
SWITCHES = ("gate", "old_gate", "day_gate", "us_end_support", "us_enter_support", "dry_u", "first_u")
PARENT_CONTINUOUS = (*archive.CONTINUOUS, "terminal_mc", "b12_readback")


def parent(root):
    record, digest = archive.sealed(root)
    verify(digest == PARENT and not record["pilot"], "B14b registered complete B14a")
    return record, digest


def labels(flux, initial_us, source, annual):
    """Extract one arm's cache and independently check its lagged uptake against the original labels."""
    d = len(flux.u)
    verify(d > 0 and annual.shape == (d,) and annual.dtype == np.bool_, "annual sequence")
    for name, v, shape in (
        ("initial us", initial_us, (11,)),
        ("u", flux.u, (d, 48, 11)),
        ("us", flux.us, (d, 48, 11)),
        ("source us", source["us"], (d, 11)),
        ("source h", source["humrel"], (d, 48)),
        ("source T", source["transpir"], (d, 48)),
    ):
        soil.numeric(name, v, shape)
    verify(flux.gate.shape == (d, 48) and flux.gate.dtype == np.bool_, "step gate")
    soil.bounded("initial us", initial_us, 1.0, tolerance=1e-10)
    soil.bounded("source us", source["us"], 1.0, tolerance=1e-10)
    soil.bounded("reconstructed us", flux.us, 1.0, tolerance=1e-10)
    np.testing.assert_array_equal(initial_us[0], 0.0)
    np.testing.assert_array_equal(source["us"][:, 0], 0.0)
    np.testing.assert_array_equal(flux.us[..., 0], 0.0)

    # Do not apply the root-weight reset to the day-entry uptake components.
    day_us = np.vstack((initial_us, flux.us[:-1, -1]))
    source_day_us = np.vstack((initial_us, source["us"][:-1]))
    old = archive.entering(initial_us, flux.us)
    old_h = old.sum(axis=-1)
    old_gate = old_h > GATE
    source_gate = source["humrel"] > GATE
    t = source["transpir"]

    # Original signed demand and the already formed previous-step us.
    old /= np.where(old_gate, old_h, 1.0)[..., None]
    old *= t[..., None]
    old[~old_gate] = 0.0
    source_day_h = source_day_us.sum(axis=-1)
    day_gate = source_day_h > GATE
    day_u = np.where(
        day_gate[:, None],
        t[:, 0, None] * (source_day_us / np.where(day_gate, source_day_h, 1.0)[:, None]),
        0.0,
    )
    controls = dict(
        u_layer=archive.max_abs(flux.u, old),
        u_total=archive.max_abs(flux.u.sum(axis=-1), np.where(source_gate, t, 0.0)),
        old_h=archive.max_abs(old_h, source["humrel"]),
        us_end=archive.max_abs(flux.us[:, -1], source["us"]),
        us_enter=archive.max_abs(day_us, source_day_us),
        us_h=archive.max_abs(day_us.sum(axis=-1), source["humrel"][:, 0]),
        us_year=archive.max_abs(day_us[annual], source_day_us[annual]),
        u_day=archive.max_abs(flux.u[:, 0], day_u),
        u_year=archive.max_abs(flux.u[annual, 0], day_u[annual]),
        gate=archive.mismatches(flux.gate, source_gate),
        old_gate=archive.mismatches(old_gate, source_gate),
        day_gate=archive.mismatches(day_gate, source_gate[:, 0]),
        us_end_support=archive.mismatches(flux.us[:, -1] > 0.0, source["us"] > 0.0),
        us_enter_support=archive.mismatches(day_us > 0.0, source_day_us > 0.0),
        dry_u=int(np.count_nonzero(flux.u[~source_gate])),
        first_u=int(np.count_nonzero(flux.u[..., 0])),
    )
    controls["passed"] = passed(controls)
    return dict(u=flux.u, us=day_us), controls


def passed(checks):
    return all(0.0 <= checks[k] <= ATOL for k in CONTINUOUS) and all(checks[k] == 0 for k in SWITCHES)


def parent_passed(checks):
    return (
        checks["passed"]
        and all(0.0 <= checks[k] <= ATOL for k in PARENT_CONTINUOUS)
        and all(checks[k] == 0 for k in archive.SWITCHES)
    )


def initialize_files(folder):
    for key, shape in SCHEMA.items():
        path = folder / f"{key}.npy"
        verify(not path.exists(), (path.name, "new labels file"))
        out = np.lib.format.open_memmap(path, mode="w+", dtype=np.float64, shape=shape)
        soil.close_mapping(out)


def store(folder, index, payload):
    """Write one arm, flush, and independently reopen its two stored slices for exact readback."""
    verify(set(payload) == set(SCHEMA), "label fields")
    checked = {key: soil.numeric(key, payload[key], shape[2:]) for key, shape in SCHEMA.items()}
    for key, shape in SCHEMA.items():
        value = checked[key]
        path = folder / f"{key}.npy"
        out = np.load(path, mmap_mode="r+", allow_pickle=False)
        try:
            verify(out.shape == shape and out.dtype == np.float64, (key, "write schema"))
            out[index] = value
            out.flush()
        finally:
            soil.close_mapping(out)
        check = np.load(path, mmap_mode="r", allow_pickle=False)
        try:
            np.testing.assert_array_equal(check[index], value, err_msg=key)
        finally:
            soil.close_mapping(check)


def fingerprint(folder):
    files = {}
    for key, shape in SCHEMA.items():
        path = folder / f"{key}.npy"
        a = np.load(path, mmap_mode="r", allow_pickle=False)
        try:
            verify(a.shape == shape and a.dtype == np.float64 and not a.flags.writeable, key)
        finally:
            soil.close_mapping(a)
        files[key] = dict(file=path.name, shape=list(shape), dtype="float64", bytes=path.stat().st_size, sha=sha(path))
    return files


def arrays(root, receipt):
    """Authenticate both cache files before returning their read-only memory maps. Caller closes them."""
    folder = Path(root) / BASE / "labels"
    verify(set(receipt["files"]) == set(SCHEMA), "B14b cache fields")
    opened = {}
    try:
        for key, shape in SCHEMA.items():
            opened[key] = archive.open_array(folder / f"{key}.npy", receipt["files"][key], shape, authenticate=True)
    except BaseException:
        for a in opened.values():
            soil.close_mapping(a)
        raise
    return opened


def matches_roster(receipts, sites):
    expected = [site + "/" + arm for site in sites for arm in ARMS]
    if list(receipts) != expected:
        return False
    return all(
        key == row["parent"]["site"] + "/" + row["parent"]["arm"]
        and parent_passed(row["parent"])
        and row["labels"]["passed"]
        and passed(row["labels"])
        and row["readback_exact"]
        for key, row in receipts.items()
    )


def sealed(root):
    root = Path(root)
    folder = root / BASE / "labels"
    marker = read_json(folder / "complete.json")
    record = read_json(folder / "run.json", marker["run"])
    upstream, digest = parent(root)
    n = N_SITES * len(ARMS)
    verify(
        marker == dict(run=marker["run"], arms=n, files=len(SCHEMA))
        and record["format"] == 1
        and record["source"] == scripts(SOURCES)
        and record["protocol"] == sha(PLAN) == PROTOCOL
        and record["archive"] == digest
        and record["sources"] == upstream["sources"]
        and record["runtime"] == upstream["runtime"]
        and record["sites"] == upstream["sites"]
        and len(record["sites"]) == N_SITES
        and record["arms"] == upstream["arms"] == list(ARMS)
        and record["physics"] == soil.trace.replay.PHYSICS
        and record["environment"] == ENV
        and type(record["cpu"]) is int
        and record["cpu"] >= 0
        and record["affinity"] == [record["cpu"]]
        and record["entries"] == n
        and record["half_hours"] == n * DAYS * 48
        and matches_roster(record["receipts"], record["sites"])
        and set(record["files"]) == set(SCHEMA)
        and not (folder / "failure.json").exists(),
        "B14b labels seal",
    )
    for key, shape in SCHEMA.items():
        path = folder / f"{key}.npy"
        proof = record["files"][key]
        verify(
            proof["file"] == path.name
            and proof["dtype"] == "float64"
            and proof["shape"] == list(shape)
            and proof["bytes"] == path.stat().st_size,
            "B14b cache file receipt",
        )
    return record, marker["run"]


def run(args):
    start, cpu = perf_counter(), process_time()
    proc, ident = runtime(args)
    ids = identity(args)
    soil.trace.batch_parents.check_runtime(args, ids)
    verify(
        proc.cpu_affinity() == [args.cpu]
        and all(os.getenv(k) == v for k, v in ENV.items())
        and args.output.resolve() == (args.root / BASE / "labels").resolve()
        and sha(PLAN) == PROTOCOL,
        "B14b registered local cache",
    )
    upstream, digest = parent(args.root)
    verify(ident == upstream["runtime"], "B14a runtime changed")
    report = dict(
        **ids,
        format=1,
        runtime=ident,
        environment=ENV,
        affinity=proc.cpu_affinity(),
        source=scripts(SOURCES),
        protocol=PROTOCOL,
        archive=digest,
        sites=upstream["sites"],
        arms=list(ARMS),
        sources=upstream["sources"],
        receipts={},
    )
    args.output.mkdir(parents=True, exist_ok=False)
    current = None

    def measure():
        info = proc.memory_info()
        report.update(
            cpu_s=process_time() - cpu,
            wall_s=perf_counter() - start,
            peak_mib=info.peak_wset / 2**20,
            private_mib=info.peak_pagefile / 2**20,
        )

    try:
        reader = archive.Reader(args.root, ident=ident)
        verify(reader.digests == upstream["sources"] and reader.b8["sites"] == upstream["sites"], "source identity")
        initialize_files(args.output)
        for i, j, site, arm, _ in reader.entries():
            current = site + "/" + arm
            c, t = process_time(), perf_counter()
            flux, proof, _ = reader.read(site, arm, strict=False)
            report["receipts"][current] = receipt = dict(parent=proof, readback_exact=False)
            verify(parent_passed(proof), (current, "B14a controls"))
            # A fresh, authenticated read of the original target supplies the restart and daily us
            # independently of the reconstruction. Only one arm is retained at a time.
            case, params, source, ref = archive.nodes.cap.inputs(reader.data, site, arm, reader.b8)
            verify(
                proof["case"] == ref["case"]
                and proof["report"] == ref["report"]
                and proof["label"] == ref["reference"][arm],
                (current, "source provenance"),
            )
            np.testing.assert_array_equal(proof["params"], params)
            annual = np.asarray(case.days.new_year)
            np.testing.assert_array_equal(annual, np.arange(DAYS) % 365 == 0)
            initial_us = np.asarray(case.state.fast.soil.soil.us)
            payload, checks = labels(flux, initial_us, source, annual)
            receipt["labels"] = checks
            verify(checks["passed"], (current, checks))
            store(args.output, (i, j), payload)
            receipt.update(readback_exact=True, cpu_s=process_time() - c, wall_s=perf_counter() - t)
            del payload, flux, source, case
            if len(report["receipts"]) % 10 == 0:
                measure()
                print(
                    len(report["receipts"]),
                    current,
                    round(report["cpu_s"], 2),
                    round(report["private_mib"]),
                    flush=True,
                )
        current = None
        verify(matches_roster(report["receipts"], report["sites"]), "complete B14b label roster")
        report["entries"] = len(report["receipts"])
        report["half_hours"] = report["entries"] * DAYS * 48
        report["files"] = fingerprint(args.output)
        reader.verify_unchanged()
        verify(
            parent(args.root)[1] == digest
            and report["source"] == scripts(SOURCES)
            and sha(PLAN) == PROTOCOL
            and proc.cpu_affinity() == [args.cpu],
            "B14b source, protocol or CPU changed",
        )
        measure()
        write(args.output / "run.json", report)
        write(
            args.output / "complete.json",
            dict(run=sha(args.output / "run.json"), arms=report["entries"], files=len(SCHEMA)),
        )
        print("complete", sealed(args.root)[1], report["cpu_s"], report["private_mib"], flush=True)
    except Exception as exc:
        measure()
        write(args.output / "failure.json", dict(current=current, reason=repr(exc), **report))
        raise


if __name__ == "__main__":
    run(cli)
