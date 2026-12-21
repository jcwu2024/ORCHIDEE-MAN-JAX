"""Read the verified six-year physical training domain into a sitewise B8 cache."""

import argparse
import os
import re
from pathlib import Path
from time import perf_counter, process_time

ENV = dict(
    PJRT_NPROC="1",
    JAX_ENABLE_X64="1",
    JAX_PLATFORMS="cpu",
    OMP_NUM_THREADS="1",
    MKL_NUM_THREADS="1",
    OPENBLAS_NUM_THREADS="1",
)
CPU = 14


def options():
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "cache", "output"):
        parser.add_argument("--" + k, type=Path, required=True)
    parser.add_argument("--cpu", type=int, choices=(CPU,), required=True)
    return parser.parse_args()


if __name__ == "__main__":
    import psutil

    cli = options()
    os.environ.update(ENV)
    psutil.Process().cpu_affinity([cli.cpu])

# ruff: noqa: E402
import numpy as np

from . import bridge_read as read
from . import bridge_trace as trace
from . import bridge_train as train
from . import daily_boundary, daily_labels, shared_data
from .compact_audit import read_json, sha
from .delivery_capture import verify
from .fit_horizon import write
from .fit_water import identity, scripts
from .memory_inputs import runtime

BASE = train.BASE / "soil"
PLAN = Path(__file__).with_name("BRIDGE_SOIL_PROTOCOL.md")
PROTOCOL = "ee0fe8058f9946644d3040fb1e15661c065e85fcbb6035670aa32e057f387d69"
SOURCES = tuple(
    dict.fromkeys(
        trace.SOURCES
        + (
            "bridge_read",
            "bridge_train",
            "daily_fit",
            "daily_boundary",
            "daily_labels",
            "shared_data",
            "training_catalog",
            "bridge_soil_archive",
        )
    )
)
ARMS = read.ARMS
N_SITES = 58
DAYS = trace.DAYS
TRAIN_DAYS = 4 * 365
CLOCK = 35040
FLOOR = shared_data.FLOOR
SCHEMA = dict(
    weather=(N_SITES, DAYS, 48, 13),
    swdown=(N_SITES, DAYS, 48),
    initial_mc=(N_SITES, 11),
    initial_h=(N_SITES,),
    reset=(N_SITES, 11),
    plant=(N_SITES, len(ARMS), DAYS, 8),
    h=(N_SITES, len(ARMS), DAYS, 48),
    growth=(N_SITES, len(ARMS), DAYS, 48),
    profile=(N_SITES, len(ARMS), DAYS, 48, 11),
    mc=(N_SITES, len(ARMS), DAYS, 11),
    roots=(N_SITES, len(ARMS), DAYS, 11),
)


def numeric(name, x, shape):
    a = np.asarray(x)
    verify(a.shape == shape and a.dtype == np.float64 and np.isfinite(a).all(), (name, "shape or precision"))
    return a


def bounded(name, value, limit, *, tolerance=0.0):
    verify(value.min() >= 0.0 and value.max() <= limit + tolerance, (name, float(value.min()), float(value.max())))


def root_check(name, value):
    bounded(name, value, 1.0, tolerance=1e-10)
    np.testing.assert_array_equal(value[..., 0], 0.0)
    np.testing.assert_allclose(value.sum(axis=-1), 1.0, atol=1e-10, rtol=0.0)


def site_fields(case):
    """Take only immutable source inputs and the common C108 starting water state."""
    verify(
        int(case.state.clock) == CLOCK and int(np.asarray(case.site.heat.njsc).item()) == 2, "C108 USDA2 initial state"
    )
    np.testing.assert_array_equal(case.days.end_clock, CLOCK + 48 * np.arange(1, DAYS + 1))
    np.testing.assert_array_equal(case.days.new_year, np.arange(DAYS) % 365 == 0)
    payload = {
        "weather": numeric("weather", daily_boundary.atmosphere(case.days), (DAYS, 48, 13)),
        "swdown": numeric("swdown", case.days.air.swdown, (DAYS, 48)),
        "initial_mc": numeric("initial_mc", case.state.fast.soil.soil.mc, (11,)),
        "initial_h": numeric("initial_h", case.state.fast.humrel, ()),
        "reset": numeric("reset", case.site.initial_roots, (11,)),
    }
    bounded("initial_mc", payload["initial_mc"], 0.41, tolerance=1e-12)
    bounded("initial_h", payload["initial_h"], 1.0, tolerance=1e-10)
    root_check("reset", payload["reset"])
    verify(payload["swdown"].min() >= 0, "physical shortwave")
    return payload


def arm_fields(case, z, sample, common):
    """Check the archived inlets, reconstruct step ends, and retain the physical targets."""
    daily_labels.validate(z, case.days.end_clock, case.state)
    verify(
        z["obs"].shape == (DAYS, 6)
        and z["carbon.valid"].dtype == bool
        and z["carbon.valid"].all()
        and np.abs(z["carbon.balance"]).max() < 1e-8
        and np.abs(z["obs"][:, 0] - z["obs"][:, 1] - z["obs"][:, 4:].sum(1)).max() < 1e-8,
        "archived physical carbon",
    )
    for key in ("soil", "canopy", "evaporation", "energy"):
        verify(np.abs(z["ledger." + key]).max() < (1e-7 if key == "energy" else 1e-8), key)
    payload = {
        "plant": numeric("plant", sample.plant, (DAYS, 8)),
        "h": numeric("h", sample.target.humrel, (DAYS, 48)),
        "growth": numeric("growth", sample.target.growth, (DAYS, 48)),
        "profile": numeric("profile", sample.target.shumdiag, (DAYS, 48, 11)),
        "mc": numeric("mc", sample.moisture, (DAYS, 11)),
        "roots": numeric("roots", sample.roots, (DAYS, 11)),
    }
    np.testing.assert_array_equal(sample.weather, common["weather"])
    np.testing.assert_array_equal(sample.qair, case.days.air.qair)
    np.testing.assert_array_equal(payload["plant"][:, -1], case.days.new_year)
    for name, value in (
        ("lai", case.state.plant.lai),
        ("veget", case.state.plant.veget),
        ("vcmax", case.state.plant.vcmax),
        ("temp_growth", case.state.plant.temp_growth),
    ):
        np.testing.assert_array_equal(z[name][0], value)
    np.testing.assert_array_equal(z["humrel"][0, 0], common["initial_h"])
    np.testing.assert_array_equal(z["humrel"][1:, 0], z["next_humrel"][:-1])
    np.testing.assert_array_equal(payload["h"][:, :-1], z["humrel"][:, 1:])
    np.testing.assert_array_equal(payload["h"][:, -1], z["next_humrel"])
    for k, src in (("growth", "growth"), ("profile", "shumdiag"), ("mc", "moisture"), ("roots", "roots")):
        np.testing.assert_array_equal(payload[k], z[src])
    for k in ("h", "growth"):
        bounded(k, payload[k], 1.0, tolerance=1e-10)
    bounded("profile", payload["profile"], 1.0)
    bounded("mc", payload["mc"], 0.41, tolerance=1e-12)
    root_check("roots", payload["roots"])
    old = numeric("starting roots", case.state.fast.soil.soil.roots, (11,))
    root_check("starting roots", old)
    previous = np.vstack((old, payload["roots"][:-1]))
    year = np.asarray(case.days.new_year)
    allowed = np.where(year[:, None], common["reset"][None, :] > 0, previous > 0)
    verify(not ((payload["roots"] > 0) & ~allowed).any(), "root support reactivated outside annual reset")
    stats = {k: [float(payload[k].min()), float(payload[k].max())] for k in ("h", "growth", "profile", "mc", "roots")}
    return payload, dict(
        ranges=stats,
        root_sum_max_abs=float(np.abs(payload["roots"].sum(axis=1) - 1).max()),
        h_seams=DAYS - 1,
        year_resets=int(year.sum()),
        zero_days=int((z["obs"][:, 0] == 0).sum()),
        carbon_max_abs=float(np.abs(z["carbon.balance"]).max()),
    )


def close_mapping(value):
    # The writer owns each view until it is flushed and closed; release mapped
    # pages after each site so aggregate cache size never becomes working memory.
    value._mmap.close()


def initialize_files(path):
    for k, shape in SCHEMA.items():
        mapping = np.lib.format.open_memmap(path / (k + ".npy"), mode="w+", dtype=np.float64, shape=shape)
        close_mapping(mapping)


def store(path, index, payload):
    for key, value in payload.items():
        mapping = np.load(path / (key + ".npy"), mmap_mode="r+", allow_pickle=False)
        try:
            verify(mapping.shape == SCHEMA[key] and mapping.dtype == np.float64, key)
            mapping[index] = value
            mapping.flush()
        finally:
            close_mapping(mapping)


def archive_site(data, site, index, path, moments):
    case = data.case(site, 6)
    _, _, folder, row = data.paths[(site, 6)]
    verify(row["site"] == site and tuple(row["arms"]) == ARMS and case.origin["case"] == row["case"], "six-year site")
    common = site_fields(case)
    moments.add(common["weather"][:TRAIN_DAYS])
    store(path, index, common)
    proof = dict(case=row["case"], report=row["report"], reference=row["arms"], arms={})
    for arm_i, arm in enumerate(ARMS):
        actual, z = shared_data.reference(folder, row, case, arm)
        np.testing.assert_array_equal(actual, case.params * np.asarray(shared_data.ARMS[arm]))
        sample = shared_data.fit.sample(case.site, case.state, case.days, z)
        payload, checks = arm_fields(case, z, sample, common)
        store(path, (index, arm_i), payload)
        proof["arms"][arm] = dict(params=actual.tolist(), label=row["arms"][arm], **checks)
    return proof


def archive_moments(path):
    """Independent two-pass computation on the written weather, never the held-out two years."""
    weather = np.load(path / "weather.npy", mmap_mode="r", allow_pickle=False)
    try:
        verify(weather.shape == SCHEMA["weather"] and weather.dtype == np.float64, "weather archive")
        n = len(weather) * TRAIN_DAYS * 48
        total = np.zeros(13, dtype=np.float64)
        for site in range(len(weather)):
            total += weather[site, :TRAIN_DAYS].sum(axis=(0, 1))
        center = total / n
        squares = np.zeros(13, dtype=np.float64)
        for site in range(len(weather)):
            squares += ((weather[site, :TRAIN_DAYS] - center) ** 2).sum(axis=(0, 1))
        return center, np.maximum(FLOOR, np.sqrt(squares / n))
    finally:
        close_mapping(weather)


def fingerprint(path):
    files = {}
    for k, shape in SCHEMA.items():
        name = path / (k + ".npy")
        mapping = np.load(name, mmap_mode="r", allow_pickle=False)
        try:
            verify(mapping.shape == shape and mapping.dtype == np.float64, k)
            files[k] = dict(
                file=name.name, sha=sha(name), bytes=name.stat().st_size, shape=list(shape), dtype="float64"
            )
        finally:
            close_mapping(mapping)
    return files


def sealed(path):
    path = Path(path)
    marker = read_json(path / "complete.json")
    r = read_json(path / "run.json", marker["run"])
    verify(
        marker == dict(run=marker["run"], sites=N_SITES, arms=N_SITES * len(ARMS), files=len(SCHEMA))
        and r["protocol"] == sha(PLAN) == PROTOCOL
        and r["source"] == scripts(SOURCES)
        and r["physics"] == trace.replay.PHYSICS
        and r["environment"] == ENV
        and r["runtime"]["backend"] == r["backend"] == "cpu"
        and r["runtime"]["x64"]
        and not r["runtime"]["disable_jit"]
        and r["precision"] == "float64"
        and r["cpu"] == CPU
        and r["sites"] == sorted(r["receipts"])
        and len(r["sites"]) == N_SITES
        and all(re.fullmatch(r"\d{3}\.0-\d{3}\.0", s) for s in r["sites"])
        and r["arms"] == list(ARMS)
        and set(r["files"]) == set(SCHEMA)
        and r["normalization"]["days"] == TRAIN_DAYS
        and r["normalization"]["unique_sites"] == N_SITES
        and not (path / "failure.json").exists(),
        "unsealed or changed B8 training archive",
    )
    numeric("weather center", r["weather_center"], (13,))
    divisor = numeric("weather divisor", r["weather_divisor"], (13,))
    verify((divisor >= FLOOR).all(), "normalization floors")
    for site, row in r["receipts"].items():
        verify(tuple(row["arms"]) == ARMS and tuple(row["reference"]) == ARMS, (site, "five physical arms"))
        for arm, proof in row["arms"].items():
            verify(
                proof["label"] == row["reference"][arm]
                and proof["h_seams"] == DAYS - 1
                and proof["year_resets"] == 6
                and proof["carbon_max_abs"] < 1e-8
                and proof["root_sum_max_abs"] <= 1e-10,
                (site, arm, "invalid physical checks"),
            )
    return r, marker["run"]


def arrays(path, r):
    """Open authenticated read-only memory maps; never materialize all sites at once."""
    path = Path(path)
    verify(set(r["files"]) == set(SCHEMA), "cache file keys")
    opened = {}
    try:
        for key, shape in SCHEMA.items():
            record = r["files"][key]
            file = path / (key + ".npy")
            verify(
                record["file"] == file.name
                and record["shape"] == list(shape)
                and record["dtype"] == "float64"
                and file.stat().st_size == record["bytes"]
                and sha(file) == record["sha"],
                (key, "archive changed"),
            )
            opened[key] = np.load(file, mmap_mode="r", allow_pickle=False)
            value = opened[key]
            verify(value.shape == shape and value.dtype == np.float64 and not value.flags.writeable, key)
    except BaseException:
        for value in opened.values():
            close_mapping(value)
        raise
    return opened


def run(args):
    c, t = process_time(), perf_counter()
    proc, ident = runtime(args)
    ids = identity(args)
    trace.batch_parents.check_runtime(args, ids)
    verify(
        args.cpu == CPU
        and proc.cpu_affinity() == [CPU]
        and all(os.getenv(k) == v for k, v in ENV.items())
        and sha(PLAN) == PROTOCOL
        and args.output.resolve() == (args.root / BASE / "archive").resolve(),
        "registered local B8 cache",
    )
    data = trace.inputs(args.root, ident)
    sites = sorted(data.rows)
    verify(len(sites) == N_SITES, "58 original training sites")
    record = dict(
        **ids,
        format=1,
        protocol=PROTOCOL,
        source=scripts(SOURCES),
        runtime=ident,
        environment=ENV,
        selection=data.evidence,
        sites=sites,
        arms=list(ARMS),
        receipts={},
    )
    args.output.mkdir(parents=True, exist_ok=False)
    current_site = None
    try:
        initialize_files(args.output)
        moments = shared_data.Moments()
        for i, site in enumerate(sites):
            current_site = site
            record["receipts"][site] = archive_site(data, site, i, args.output, moments)
            record.update(
                cpu_s=process_time() - c, wall_s=perf_counter() - t, peak_mib=proc.memory_info().peak_wset / 2**20
            )
            verify(proc.cpu_affinity() == [CPU], "CPU affinity")
            write(args.output / "run.json", record)
            if (i + 1) % 5 == 0 or i + 1 == len(sites):
                print(i + 1, site, round(record["cpu_s"], 2), flush=True)
        current_site = None
        scale = moments.scale(FLOOR)
        center, divisor = archive_moments(args.output)
        np.testing.assert_allclose(center, scale.offset, atol=1e-12, rtol=1e-12)
        np.testing.assert_allclose(divisor, scale.divisor, atol=1e-12, rtol=1e-12)
        verify(moments.count == N_SITES * TRAIN_DAYS * 48, "unique normalization points")
        record.update(
            weather_center=scale.offset.tolist(),
            weather_divisor=scale.divisor.tolist(),
            normalization=dict(
                days=TRAIN_DAYS,
                unique_sites=N_SITES,
                points=moments.count,
                center_max_abs=float(np.abs(center - scale.offset).max()),
                divisor_max_abs=float(np.abs(divisor - scale.divisor).max()),
            ),
            files=fingerprint(args.output),
        )
        verify(
            trace.inputs(args.root, ident).evidence == data.evidence
            and record["source"] == scripts(SOURCES)
            and sha(PLAN) == PROTOCOL,
            "frozen source or training receipt changed",
        )
        record.update(
            cpu_s=process_time() - c, wall_s=perf_counter() - t, peak_mib=proc.memory_info().peak_wset / 2**20
        )
        write(args.output / "run.json", record)
    except Exception as e:
        write(
            args.output / "failure.json",
            dict(
                current_site=current_site,
                reason=repr(e),
                **dict(
                    record,
                    cpu_s=process_time() - c,
                    wall_s=perf_counter() - t,
                    peak_mib=proc.memory_info().peak_wset / 2**20,
                ),
            ),
        )
        raise
    write(
        args.output / "complete.json",
        dict(run=sha(args.output / "run.json"), sites=N_SITES, arms=N_SITES * len(ARMS), files=len(SCHEMA)),
    )
    print("complete", sealed(args.output)[1], record["cpu_s"], record["peak_mib"], flush=True)


if __name__ == "__main__":
    run(cli)
