"""Export the frozen B15 M48 seed-43 training examples for a portable CPU replay."""

import argparse
import os
import shutil
from pathlib import Path
from time import perf_counter, process_time
from types import SimpleNamespace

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
    for key in ("root", "output", "cache"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--cpu", type=int, required=True)
    return parser.parse_args(argv)


if __name__ == "__main__":
    import psutil

    cli = options()
    os.environ.update(ENV)
    psutil.Process().cpu_affinity([cli.cpu])

# ruff: noqa: E402

import numpy as np

from . import bridge_expand_fit as expand
from . import training_data
from . import training_replay as replay
from .compact_driver import Atmosphere
from .delivery_capture import verify
from .fit_horizon import write
from .fit_water import identity, scripts
from .memory_inputs import runtime

FORMAT = 1
PURPOSE = "B15 M48 seed-43 20-long-site training replay"
SEED, RATE, EPOCHS, UPDATES = 43, 0.00025, 10, 1450
NETWORK = dict(width=24, memory=48, seed=SEED)
PARAMETERS = 34512
B15_RELEASE = "d06bc361044b6fa3fbf311174110eb6d47ce2f2369a3ee7128799542d5827382"
ARMS = tuple(expand.data.ARMS)
CLOCK = 35040
REFERENCE_STEPS = (1, 2, 3, 4, 5, UPDATES)
CHECKPOINT_STEPS = (0, 1, 5, UPDATES)
SOURCES = tuple(
    dict.fromkeys(
        (
            *expand.SOURCES,
            *training_data.SOURCES,
            "training_probe",
            "training_parallel",
            "window_fit",
            "bridge_scale_package",
            "bridge_scale_remote",
        )
    )
)


def stamp(path):
    value = path.stat()
    return value.st_size, value.st_mtime_ns, value.st_ctime_ns, value.st_ino


def is_digest(value):
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def file_receipt(folder, relative):
    path = folder / relative
    before = stamp(path)
    digest = replay.file_sha(path)
    verify(stamp(path) == before, "archive changed while hashing")
    return dict(file=relative, sha=digest, bytes=before[0])


def archive_path(folder, receipt, relative):
    verify(
        receipt["file"] == relative
        and is_digest(receipt["sha"])
        and type(receipt["bytes"]) is int
        and receipt["bytes"] > 0,
        "unexpected archive receipt",
    )
    path = folder / relative
    verify(
        path.is_file() and not path.is_symlink() and path.resolve().is_relative_to(folder.resolve()),
        "archive outside package",
    )
    verify(path.stat().st_size == receipt["bytes"], "archive size changed")
    return path


def verify_file(folder, receipt, relative):
    path = archive_path(folder, receipt, relative)
    before = stamp(path)
    verify(replay.file_sha(path) == receipt["sha"] and stamp(path) == before, "archive hash changed")
    return before


def read_archive(folder, receipt, relative, *, checked_stamp=None):
    path = archive_path(folder, receipt, relative)
    before = verify_file(folder, receipt, relative) if checked_stamp is None else checked_stamp
    verify(stamp(path) == before, "archive changed after verification")
    with np.load(path, allow_pickle=False) as store:
        verify(len(store.files) == len(set(store.files)) and bool(store.files), "duplicate or empty numeric archive")
        fields = {k: store[k] for k in store.files}
    verify(stamp(path) == before, "archive changed during decompression")
    return fields


def exact_fields(a, b):
    """Lossless equality, including the signed representation of floating-point zero."""
    verify(a.keys() == b.keys(), "changed numeric field names")
    for key, x in a.items():
        y = b[key]
        verify(
            x.shape == y.shape
            and x.dtype == y.dtype
            and np.array_equal(x, y)
            and (x.dtype.kind != "f" or np.array_equal(np.signbit(x), np.signbit(y))),
            f"changed numeric field {key}",
        )


def save_archive(folder, relative, fields):
    path = folder / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        np.savez_compressed(stream, **fields)
    receipt = file_receipt(folder, relative)
    exact_fields(fields, read_archive(folder, receipt, relative))
    return receipt


def split_fields(fields, years):
    """Only trainer arguments are admitted: static initial state and the chosen training interval."""
    verify(years in (6, 24), "only registered training years")
    n = 365 * years
    groups = {key.split(".", 1)[0] for key in fields}
    verify(groups == {"site", "column", "params", "days", "target"}, "unexpected trainer argument")
    for key, value in fields.items():
        verify(
            isinstance(value, np.ndarray) and value.dtype.kind in "biuf" and np.isfinite(value).all(),
            "invalid numeric input",
        )
        if key.startswith(("days.", "target.")):
            verify(value.ndim > 0 and value.shape[0] == n, f"outside registered window: {key}")
        elif key.startswith(("site.", "column.")):
            verify(all(dim < n for dim in value.shape), f"unexpected temporal initial field: {key}")
    verify(
        fields["params"].shape == (4,)
        and fields["column.clock"].shape == ()
        and int(fields["column.clock"]) == CLOCK
        and fields["site.tide"].shape == (1, 584)
        and fields["days.end_clock"].dtype.kind in "iu"
        and fields["days.new_year"].dtype.kind == "b"
        and fields["days.met"].shape == (n, 48, 13)
        and all(fields[f"days.air.{name}"].shape == (n, 48) for name in Atmosphere._fields)
        and fields["target.obs"].shape == (n, 6)
        and fields["target.end.humrel"].shape == fields["target.end.qsurf"].shape == (n, 48)
        and fields["target.end.stempdiag"].shape == fields["target.end.shumdiag"].shape == (n, 48, 11)
        and fields["target.moisture"].shape == fields["target.roots"].shape == (n, 11),
        "unexpected B15 training argument shape",
    )
    np.testing.assert_array_equal(fields["days.end_clock"], CLOCK + 48 * np.arange(1, n + 1))
    np.testing.assert_array_equal(fields["days.new_year"], np.arange(n) % 365 == 0)
    shared = {k: v for k, v in fields.items() if k.startswith(("site.", "column.", "days."))}
    arm = {k: v for k, v in fields.items() if k == "params" or k.startswith("target.")}
    verify(len(shared) + len(arm) == len(fields), "unexpected nested field")
    return shared, arm


def site_directory(index):
    return f"cases/{index:02d}"


def site_archives(folder, index, site, years, dataset):
    """Write one shared immutable case plus five individual target/parameter archives."""
    base = site_directory(index)
    common, shared_receipt, arms = None, None, {}
    raw_bytes = 0
    for arm in ARMS:
        item = dataset.coupled(site, arm, years)
        verify(len(item) == 5, "unexpected extra training diagnostics")
        fields = training_data.pack(item)
        shared, sample = split_fields(fields, years)
        if common is None:
            common = shared
            shared_receipt = save_archive(folder, f"{base}/shared.npz", common)
            raw_bytes += sum(v.nbytes for v in common.values())
        else:
            exact_fields(common, shared)
        raw_bytes += sum(v.nbytes for v in sample.values())
        receipt = save_archive(folder, f"{base}/{arm}.npz", sample)
        # Exercise the real portable constructor once for each numeric schema.
        restored = training_data.unpack(dict(common, **sample), years)
        exact_fields(fields, training_data.pack(restored))
        arms[arm] = receipt
        del fields, shared, sample, item, restored
    return dict(years=years, shared=shared_receipt, arms=arms, raw_bytes=raw_bytes)


def archive_inventory(sites, initial_files):
    result = dict(
        archives=len(initial_files) + sum(1 + len(r["arms"]) for r in sites.values()),
        examples=sum(len(r["arms"]) for r in sites.values()),
        initial_bytes=sum(r["bytes"] for r in initial_files.values()),
        shared_bytes=sum(r["shared"]["bytes"] for r in sites.values()),
        arm_bytes=sum(a["bytes"] for r in sites.values() for a in r["arms"].values()),
        raw_data_bytes=sum(r["raw_bytes"] for r in sites.values()),
    )
    result["compressed_bytes"] = result["initial_bytes"] + result["shared_bytes"] + result["arm_bytes"]
    return result


def expected_schedule(years):
    verify(
        len(years) == 58 and set(years.values()) == {6, 24} and sum(y == 24 for y in years.values()) == 20,
        "B15 58-site/20-long roster",
    )
    tasks = expand.parents.schedule(list(years), SEED, EPOCHS)
    verify(
        len(tasks) == UPDATES and sum(years[s] for _, keys in tasks for s, _ in keys) == 35400,
        "B15 fixed training exposure",
    )
    return tasks


def reference_history(record):
    fields = ("step", "epoch", "loss", "norm", "update", "cpu_s", "wall_s")
    rows = {}
    for step in REFERENCE_STEPS:
        original = record["history"][step - 1]
        rows[str(step)] = dict(
            **{k: original[k] for k in fields},
            examples=[{k: e[k] for k in ("key", "years", "loss", "parts", "stats")} for e in original["examples"]],
        )
    return dict(
        rows=rows,
        checkpoints={
            str(step): {k: record["checkpoints"][str(step)][k] for k in ("sha", "optimizer_sha")}
            for step in CHECKPOINT_STEPS
        },
        times={k: record[k] for k in ("cpu_s", "wall_s", "peak_mib")},
    )


def checkpoint_files(folder, record, source):
    entry = record["checkpoints"]["0"]
    weights, optimizer = expand.window_fit.ck_files(0)
    verify(entry["file"] == weights and entry["optimizer"] == optimizer, "initial checkpoint names")
    receipts = {}
    for name, digest in ((weights, entry["sha"]), (optimizer, entry["optimizer_sha"])):
        with (source / name).open("rb") as src, (folder / name).open("xb") as dest:
            shutil.copyfileobj(src, dest)
        receipt = file_receipt(folder, name)
        verify(receipt["sha"] == digest, "copied initial checkpoint changed")
        receipts[name] = receipt
    return dict(entry), receipts


def binding(record, fit_stamp):
    c = record["contract"]
    verify(
        fit_stamp == B15_RELEASE
        and record["network"] == NETWORK
        and record["parameters"] == PARAMETERS
        and record["rate"] == RATE
        and record["epochs"] == EPOCHS
        and record["batch"] == 2
        and record["offset"] == 0
        and c["seed"] == SEED
        and c["normalization_years"] == 6
        and c["total_years"] == 35400
        and record["starting"]["step"] == 2900
        and record["starting"]["weights"] == record["initial"]["sha"]
        and record["completed"] == len(record["history"]) == UPDATES
        and record["physics"] == replay.PHYSICS
        and c["protocol"] == expand.study.PROTOCOL
        and tuple(record["arms"]) == ARMS
        and len(record["components"]) == 15
        and len(record["summary"]) == 9,
        "B15 original completed 20-long-site fit",
    )
    return dict(
        protocol=c["protocol"],
        physics=record["physics"],
        fit=fit_stamp,
        seed=SEED,
        network=NETWORK,
        parameters=PARAMETERS,
        rate=RATE,
        epochs=EPOCHS,
        batch=2,
        updates=UPDATES,
        total_years=35400,
        normalization_years=6,
        arms=list(ARMS),
        components=record["components"],
        summary=record["summary"],
        starting={k: record["starting"][k] for k in ("report", "step", "weights", "network")},
        initial=dict(record["initial"]),
        schedule=c["schedule"],
        original_fit=c["original_fit"],
        selection=c["selection"],
        expansion=c["expansion"],
        zero_control=c["zero_control"],
        pilot=c["pilot"],
    )


def pack(args):
    import jax

    start, cpu = perf_counter(), process_time()
    proc, ident = runtime(args)
    ids = identity(args)
    expand.parents.check_runtime(args, ids)
    root, dest = args.root, args.output
    source = expand.folder(root, "fit", SEED)
    verify(
        not dest.exists()
        and not dest.resolve().is_relative_to(source.resolve())
        and not source.resolve().is_relative_to(dest.resolve()),
        "fresh package output separate from the frozen fit",
    )
    spec, tasks, inputs, reference, _ = expand.definition(root, SEED, "fit")
    record, fit_stamp = expand.sealed(source, spec, tasks)
    years = spec["contract"]["years"]
    verify(record["runtime"] == ident and tasks == expected_schedule(years), "B15 runtime or schedule changed")
    contract = binding(record, fit_stamp)
    source_ids = scripts(SOURCES)
    dataset = expand.scale_base_fit.Subset(spec, inputs, ident)
    dataset.cache_size = 1
    verify(
        list(dataset.rows) == list(years) and set(dataset.extended) == {s for s in years if years[s] == 24},
        "training-only catalog",
    )
    # Match the pretraining endpoint and fresh Adam against the same origin used by B15 itself.
    init, _ = expand.shared_fit.optimizer(RATE)
    initial = expand.batch.initialize(
        SimpleNamespace(resume=None), SimpleNamespace(record=record, reference=reference), init
    )
    archived = expand.parents.restore(source, record, 0)
    jax.tree.map(np.testing.assert_array_equal, initial, archived)
    del initial, archived
    dest.mkdir(parents=True, exist_ok=False)
    checkpoint, files = checkpoint_files(dest, record, source)
    sites = {}
    try:
        for index, (site, duration) in enumerate(years.items()):
            verify(proc.cpu_affinity() == [args.cpu], "CPU affinity changed")
            tick, work = perf_counter(), process_time()
            row = site_archives(dest, index, site, duration, dataset)
            kind, _, _, proof = dataset.paths[site, duration]
            row["origin"] = dict(
                kind=kind, case=proof["case"], report=proof["report"], arms={a: proof["arms"][a] for a in ARMS}
            )
            sites[site] = row
            dataset.cases.clear()
            row.update(cpu_s=process_time() - work, wall_s=perf_counter() - tick)
            size = row["shared"]["bytes"] + sum(a["bytes"] for a in row["arms"].values())
            print(site, duration, size, round(process_time() - cpu, 2), flush=True)
        verify(
            source_ids == scripts(SOURCES)
            and replay.file_sha(source / "run.json") == fit_stamp
            and replay.file_sha(expand.study.PLAN) == expand.study.PROTOCOL,
            "training source or verified fit changed during export",
        )
        info = dict(
            format=FORMAT,
            purpose=PURPOSE,
            binding=contract,
            source=source_ids,
            producer_git=ids["git"],
            producer_runtime=ident,
            producer_versions={k: ids[k] for k in ("jax", "numpy", "optax")},
            years=years,
            tasks=tasks,
            sites=sites,
            initial=checkpoint,
            initial_files=files,
            inventory=archive_inventory(sites, files),
            reference=reference_history(record),
            cpu=args.cpu,
            cpu_s=process_time() - cpu,
            wall_s=perf_counter() - start,
            peak_mib=proc.memory_info().peak_wset / 2**20,
            peak_private_mib=proc.memory_info().peak_pagefile / 2**20,
        )
        write(dest / "run.json", info)
        digest = replay.file_sha(dest / "run.json")
        write(dest / "complete.json", dict(run=digest))
        print("package", digest, len(sites), 5 * len(sites), flush=True)
        return digest
    except Exception as exc:
        write(
            dest / "failure.json",
            dict(
                reason=repr(exc), completed_sites=list(sites), cpu_s=process_time() - cpu, wall_s=perf_counter() - start
            ),
        )
        raise


if __name__ == "__main__":
    pack(cli)
