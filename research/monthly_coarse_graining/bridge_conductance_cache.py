"""B11a: frozen M48 estimates and the original C3 at their carried entry humidity."""

import argparse
import os
from pathlib import Path
from time import perf_counter, process_time
from typing import NamedTuple

CPU = 20
ENV = dict(
    PJRT_NPROC="1",
    JAX_ENABLE_X64="1",
    JAX_PLATFORMS="cpu",
    OMP_NUM_THREADS="1",
    MKL_NUM_THREADS="1",
    OPENBLAS_NUM_THREADS="1",
)


def options():
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "archive", "output", "cache"):
        parser.add_argument("--" + k, type=Path, required=True)
    parser.add_argument("--cpu", type=int, choices=(CPU,), required=True)
    return parser.parse_args()


if __name__ == "__main__":
    import psutil

    cli = options()
    os.environ.update(ENV)
    psutil.Process().cpu_affinity([cli.cpu])

# ruff: noqa: E402
import jax
import jax.numpy as jnp
import numpy as np

from . import bridge_soil_archive as archive
from . import bridge_soil_eval as old
from . import bridge_soil_report as report
from . import bridge_trace as trace
from . import bridge_train as train
from . import daily_canopy, rooted_boundary, shared_data
from .compact_audit import read_json, sha
from .delivery_capture import verify
from .fit_horizon import write
from .fit_water import identity, scripts
from .memory_inputs import runtime

BASE = train.BASE / "conductance"
PLAN = Path(__file__).with_name("BRIDGE_CONDUCTANCE_PROTOCOL.md")
PROTOCOL = "ca6ee19f88a482b26fb866d1647fb777b9117ff43550b0779feedcb4c01ddaa7"
SOURCES = tuple(dict.fromkeys((*old.source_files(), "bridge_soil_report", "daily_canopy", "bridge_conductance_cache")))
SEEDS = old.SEEDS
ARMS = old.ARMS
N_SITES = archive.N_SITES
DAYS = old.DAYS
CLOCK = 35040
ATOL = 1e-8
GS_SCALE = 0.25
PILOT = old.PILOT_SITE
STEP_SHAPE = (N_SITES, len(ARMS), DAYS, 48)
SEED_SCHEMA = dict(
    wet=(*STEP_SHAPE, 11),
    amount=(*STEP_SHAPE, 11),
    h=STEP_SHAPE,
    growth=STEP_SHAPE,
    dq=STEP_SHAPE,
    gs=STEP_SHAPE,
)
TARGET_SCHEMA = dict(target_dq=STEP_SHAPE, transpir=STEP_SHAPE)
SCHEMA = {"shared": TARGET_SCHEMA, **{str(seed): SEED_SCHEMA for seed in SEEDS}}


class Plant(NamedTuple):
    lai: object
    veget: object
    vcmax: object
    temp_growth: object


class Air(NamedTuple):
    swdown: object
    temp_air: object
    pb: object
    ccanopy: object


def evaluate_days(site, plant, air, inundation, h, q):
    """Each map body is the exact original one-day C3, without year-sized vmap."""

    def one(row):
        canopy, atmosphere, tide, inlet_h, inlet_q = row
        return daily_canopy.evaluate(site, canopy, atmosphere, tide, inlet_h, inlet_q)

    return jax.lax.map(one, (plant, air, inundation, h, q))


def inlet(initial, ends):
    values = trace.inlet(initial, ends)
    np.testing.assert_array_equal(values[0, 0], initial)
    np.testing.assert_array_equal(values[:, 1:], ends[:, :-1])
    np.testing.assert_array_equal(values[1:, 0], ends[:-1, -1])
    return values


def numeric(name, value, shape):
    value = np.asarray(value)
    verify(value.shape == shape and value.dtype == np.float64 and np.isfinite(value).all(), (name, "shape/finite"))
    return value


def gs_transform(x):
    return jnp.arctan(x / GS_SCALE)


transform_gradient = jax.jit(jax.vmap(jax.grad(gs_transform)))


def gs_stats(gs, active):
    values = np.asarray(gs)
    verify(values.shape == active.shape and active.dtype == bool and np.isfinite(values).all(), "finite source gs")
    verify(np.all(values[~active] == 0), "inactive gs must be zero")
    transformed = np.arctan(values / GS_SCALE)
    derivative = (1.0 / GS_SCALE) / (1.0 + (values / GS_SCALE) ** 2)
    verify(np.isfinite(transformed).all() and np.isfinite(derivative).all(), "finite conductance transform")
    probes = np.array([values.min(), -GS_SCALE, 0.0, GS_SCALE, values.max()])
    analytic = (1.0 / GS_SCALE) / (1.0 + (probes / GS_SCALE) ** 2)
    automatic = np.asarray(transform_gradient(probes))
    np.testing.assert_allclose(automatic, analytic, atol=1e-14, rtol=1e-12)
    return dict(
        steps=values.size,
        active=int(active.sum()),
        minimum=float(values.min()),
        maximum=float(values.max()),
        negative=int((values < 0).sum()),
        zeros=int((values == 0).sum()),
        above={str(level): int((abs(values) > level).sum()) for level in (1, 100, 10000, 1000000)},
        transformed=[float(transformed.min()), float(transformed.max())],
        derivative=[float(derivative.min()), float(derivative.max())],
        gradient_max_abs=float(np.abs(analytic - automatic).max()),
    )


def c3_compare(z, actual):
    verify(actual.assimilate.shape == z["active"].shape, "physical C3 active shape")
    gpp, gs, active = np.asarray(actual.gpp), np.asarray(actual.gsmean), np.asarray(actual.assimilate)
    verify(gpp.shape == gs.shape == active.shape and np.isfinite(gpp).all(), "C3 physical control")
    gd = np.abs(gpp - z["gpp"])
    sd = np.abs(gs - z["gsmean"])
    td = np.abs(np.arctan(gs / GS_SCALE) - np.arctan(z["gsmean"] / GS_SCALE))
    different = active != z["active"]
    result = dict(
        active_mismatch=int(different.sum()),
        gpp_max_abs=float(gd.max()),
        gpp_over=int((gd > ATOL).sum()),
        gs_max_abs=float(sd.max()),
        gs_mae=float(sd.mean()),
        gs_over=int((sd > ATOL).sum()),
        transformed_max_abs=float(td.max()),
        transformed_over=int((td > ATOL).sum()),
        physical=gs_stats(z["gsmean"], z["active"]),
        replay=gs_stats(gs, active),
    )
    result["pass_all"] = not (result["active_mismatch"] or result["gpp_over"] or result["transformed_over"])
    if not result["pass_all"]:
        failures = different | (gd > ATOL) | (td > ATOL)
        indices = np.argwhere(failures)[:10]
        result["examples"] = [
            dict(
                day=int(i),
                slot=int(j),
                clock=CLOCK + int(i) * 48 + int(j) + 1,
                h=float(z["humrel"][i, j]),
                q=float(z["qsurf"][i, j]),
                gs=[float(z["gsmean"][i, j]), float(gs[i, j])],
                gpp=[float(z["gpp"][i, j]), float(gpp[i, j])],
                transformed_abs=float(td[i, j]),
                active=[bool(z["active"][i, j]), bool(active[i, j])],
            )
            for i, j in indices
        ]
    return result


def compare_old(path, receipt, target, output):
    predicted = old.Output(output.end.humrel, output.end.growth, output.end.shumdiag, output.moisture, output.roots)
    raw = report.checked_payload(path, receipt, target, old=True)
    replayed = old.packet(target, predicted)
    values = {}
    for key, ref in raw.items():
        new = replayed[key]
        verify(new.shape == ref.shape and new.dtype == ref.dtype, (key, "B8 payload schema"))
        if ref.dtype.kind in "biu":
            np.testing.assert_array_equal(ref, new)
            values[key] = 0.0
        else:
            values[key] = float(np.abs(ref - new).max())
            verify(values[key] <= ATOL, (key, "B8 old replay", values[key]))
    np.testing.assert_array_equal(raw["h"] > old.GATE, predicted.h > old.GATE)
    np.testing.assert_array_equal(raw["roots"] > 0, predicted.roots > 0)
    np.testing.assert_array_equal(output.end.shumdiag, np.where(output.wet > 0, output.amount, 0.0))
    return predicted, values


def physical_inputs(case, z, sample, payload, arm_index):
    np.testing.assert_array_equal(sample.weather, payload["weather"])
    np.testing.assert_array_equal(sample.qair, case.days.air.qair)
    np.testing.assert_array_equal(sample.plant, payload["plant"][arm_index])
    for k, a in (
        ("h", sample.target.humrel),
        ("growth", sample.target.growth),
        ("profile", sample.target.shumdiag),
        ("mc", sample.moisture),
        ("roots", sample.roots),
    ):
        np.testing.assert_array_equal(a, payload[k][arm_index])
    h = inlet(case.state.fast.humrel, np.asarray(sample.target.humrel))
    q = inlet(case.state.fast.qsurf, np.asarray(sample.target.qsurf))
    np.testing.assert_array_equal(h, z["humrel"])
    np.testing.assert_array_equal(q, z["qsurf"])
    plant = Plant(*(numeric(k, z[k], (DAYS,)) for k in Plant._fields))
    air = Air(*(numeric(k, getattr(case.days.air, k), (DAYS, 48)) for k in Air._fields))
    tide = numeric("inundation", z["inundation"], (DAYS,))
    return plant, air, tide, h, q


def filename(group, key):
    return f"{key}.npy" if group == "shared" else f"{group}-{key}.npy"


def initialize_files(path):
    for group, fields in SCHEMA.items():
        for key, shape in fields.items():
            mapping = np.lib.format.open_memmap(path / filename(group, key), mode="w+", dtype=np.float64, shape=shape)
            archive.close_mapping(mapping)


def store(path, group, index, payload):
    for key, value in payload.items():
        shape = SCHEMA[group][key]
        checked = numeric(key, value, shape[2:])
        mapping = np.load(path / filename(group, key), mmap_mode="r+", allow_pickle=False)
        try:
            verify(mapping.shape == shape and mapping.dtype == np.float64, (group, key))
            mapping[index] = checked
            mapping.flush()
        finally:
            archive.close_mapping(mapping)


def fingerprint(path):
    result = {}
    for group, fields in SCHEMA.items():
        result[group] = {}
        for key, shape in fields.items():
            name = path / filename(group, key)
            mapping = np.load(name, mmap_mode="r", allow_pickle=False)
            try:
                verify(mapping.shape == shape and mapping.dtype == np.float64, (group, key))
                result[group][key] = dict(
                    file=name.name, shape=list(shape), dtype="float64", bytes=name.stat().st_size, sha=sha(name)
                )
            finally:
                archive.close_mapping(mapping)
    return result


def arrays(path, record, seed):
    """Authenticated read-only maps for one frozen seed, plus shared teacher targets."""
    path = Path(path)
    verify(seed in SEEDS and set(record["files"]) == set(SCHEMA), "B11 cache groups")
    opened = {}
    try:
        for group in ("shared", str(seed)):
            verify(set(record["files"][group]) == set(SCHEMA[group]), (group, "cache fields"))
            for key, shape in SCHEMA[group].items():
                proof = record["files"][group][key]
                file = path / filename(group, key)
                verify(
                    proof["file"] == file.name
                    and proof["shape"] == list(shape)
                    and proof["dtype"] == "float64"
                    and file.stat().st_size == proof["bytes"]
                    and sha(file) == proof["sha"],
                    (group, key, "cache changed"),
                )
                opened[key] = np.load(file, mmap_mode="r", allow_pickle=False)
                value = opened[key]
                verify(value.shape == shape and value.dtype == np.float64 and not value.flags.writeable, key)
    except BaseException:
        for value in opened.values():
            archive.close_mapping(value)
        raise
    return opened


def read_inputs(args, ident):
    physical, digest = archive.sealed(args.archive)
    verify(physical["runtime"] == ident and physical["arms"] == list(ARMS), "B8 teacher identity")
    maps = archive.arrays(args.archive, physical)
    for value in maps.values():
        archive.close_mapping(value)
    data = trace.inputs(args.root, ident)
    verify(sorted(data.rows) == physical["sites"] and data.evidence == physical["selection"], "six-year cohort")
    jobs, weights = {}, {}
    for seed in SEEDS:
        folder = args.root / archive.BASE / "eval/old" / str(seed)
        r, proof = old.sealed(folder)
        p, norm, checkpoint = trace.weights(args.root, ident, data, "extended", seed)
        verify(
            r["mode"] == "old"
            and r["seed"] == seed
            and not r["pilot"]
            and r["archive"] == digest
            and r["sites"] == physical["sites"]
            and r["runtime"] == ident
            and r["checkpoint"] == checkpoint,
            ("B8 old provenance", seed),
        )
        jobs[seed] = folder, r, proof
        weights[seed] = jax.device_put((p, norm))
    return physical, digest, data, jobs, weights


def archive_site(args, physical, data, jobs, weights, kernels, site, proof, current):
    index = physical["sites"].index(site)
    ref = physical["receipts"][site]
    payload = old.read_site(args.archive, physical, index)
    case = data.case(site, 6)
    _, _, folder, row = data.paths[(site, 6)]
    verify(
        case.origin["case"] == ref["case"] == row["case"]
        and row["report"] == ref["report"]
        and row["arms"] == ref["reference"]
        and int(case.state.clock) == CLOCK,
        "B11 six-year case",
    )
    year = np.asarray(case.days.new_year)
    np.testing.assert_array_equal(year, np.arange(DAYS) % 365 == 0)
    np.testing.assert_array_equal(case.days.end_clock, CLOCK + 48 * np.arange(1, DAYS + 1))
    np.testing.assert_array_equal(case.site.initial_roots, payload["reset"])
    np.testing.assert_array_equal(case.days.air.swdown, payload["swdown"])
    initial = old.State(payload["initial_mc"], payload["reset"], payload["initial_h"])
    np.testing.assert_array_equal(case.state.fast.soil.soil.mc, initial.mc)
    np.testing.assert_array_equal(case.state.fast.humrel, initial.h)
    tickets = {}
    for seed, (location, record, _) in jobs.items():
        ticket = read_json(location / site / "site.json", record["receipts"][site])
        verify(
            ticket["site"] == site
            and ticket["case"] == ref["case"]
            and ticket["teacher"] == ref["report"]
            and ticket["reference"] == ref["reference"]
            and tuple(ticket["conditions"]) == ("free",),
            "B8 old site ticket",
        )
        tickets[seed] = ticket["conditions"]["free"]
    proof.update(case=row["case"], report=row["report"], reference=row["arms"], arms={})
    for arm_i, arm in enumerate(ARMS):
        current.update(site=site, arm=arm, seed=None)
        actual, z = shared_data.reference(folder, row, case, arm)
        np.testing.assert_array_equal(actual, ref["arms"][arm]["params"])
        np.testing.assert_array_equal(actual, case.params * np.asarray(shared_data.ARMS[arm]))
        sample = shared_data.fit.sample(case.site, case.state, case.days, z)
        checked = dict(label=row["arms"][arm], params=actual.tolist(), seeds={})
        proof["arms"][arm] = checked
        plant, air, tide, h, q = physical_inputs(case, z, sample, payload, arm_i)
        control, timing = kernels["c3"](case.site, plant, air, tide, h, q)
        control = jax.device_get(control)
        checked["control"] = dict(**c3_compare(z, control), timing=timing)
        verify(checked["control"]["pass_all"], (site, arm, "physical C3 gate"))
        target = old.site_target(payload, arm_i)
        dq = (np.asarray(sample.target.qsurf) - np.asarray(sample.qair)) * 1000.0
        store(args.output, "shared", (index, arm_i), dict(target_dq=dq, transpir=z["transpir"]))
        old_sample = old.OldSample(sample.initial, sample.weather, sample.plant, sample.qair)
        one = old.OldSample(sample.initial, sample.weather[:1], sample.plant[:1], sample.qair[:1])
        for seed in SEEDS:
            current["seed"] = seed
            attempt = tickets[seed][arm]
            verify(attempt["status"] == "ok" and attempt["raw"]["file"] == f"free-{arm}.npz", (site, seed, arm))
            report.validate_control(attempt["checks"])
            p, norm = weights[seed]
            first, single = kernels["single"](p, norm, one, initial.roots, initial.h, year[:1])
            output, timing = kernels["model"](p, norm, old_sample, initial.roots, initial.h, year)
            first, output = jax.device_get((first, output))
            first_output = old.Output(
                first.end.humrel[0], first.end.growth[0], first.end.shumdiag[0], first.moisture[0], first.roots[0]
            )
            pred, differences = compare_old(jobs[seed][0] / site, attempt["raw"], target, output)
            checks = old.verify_rollout(
                pred,
                None,
                first_output,
                initial,
                old.previous(initial, target),
                year,
                initial.roots,
                False,
                False,
                old=True,
            )
            estimated_h = inlet(case.state.fast.humrel, np.asarray(output.end.humrel))
            estimated_q = inlet(case.state.fast.qsurf, np.asarray(output.end.qsurf))
            candidate, c3_time = kernels["c3"](case.site, plant, air, tide, estimated_h, estimated_q)
            candidate = jax.device_get(candidate)
            verify(np.isfinite(candidate.gpp).all(), "estimated C3 GPP")
            stats = gs_stats(candidate.gsmean, candidate.assimilate)
            store(
                args.output,
                str(seed),
                (index, arm_i),
                dict(
                    wet=output.wet,
                    amount=output.amount,
                    h=output.end.humrel,
                    growth=output.end.growth,
                    dq=(output.end.qsurf - sample.qair) * 1000.0,
                    gs=candidate.gsmean,
                ),
            )
            checked["seeds"][str(seed)] = dict(
                old=attempt["raw"]["sha"],
                replay=differences,
                controls=checks,
                single=single,
                execution=timing,
                c3=c3_time,
                gs=stats,
            )
            del first, output, pred, candidate, estimated_h, estimated_q
        print(site, arm, "C3", checked["control"]["gpp_max_abs"], checked["control"]["transformed_max_abs"], flush=True)
        del z, sample, control, plant, air, tide, h, q, old_sample, one, target


def sealed(path):
    path = Path(path)
    marker = read_json(path / "complete.json")
    r = read_json(path / "run.json", marker["run"])
    pilot, pilot_sha = read_json(path / "pilot.json"), sha(path / "pilot.json")
    verify(
        marker == dict(run=marker["run"], sites=N_SITES, arms=N_SITES * len(ARMS), seeds=list(SEEDS))
        and r["protocol"] == sha(PLAN) == PROTOCOL
        and r["source"] == scripts(SOURCES)
        and r["environment"] == ENV
        and r["cpu"] == CPU
        and r["physics"] == trace.replay.PHYSICS
        and r["runtime"]["backend"] == "cpu"
        and r["runtime"]["x64"]
        and r["arms"] == list(ARMS)
        and r["sites"] == sorted(r["receipts"])
        and len(r["sites"]) == N_SITES
        and r["pilot"] == pilot_sha
        and pilot == r["receipts"][PILOT]
        and not (path / "failure.json").exists()
        and set(r["files"]) == set(SCHEMA),
        "B11 complete cache",
    )
    for s, info in r["receipts"].items():
        verify(tuple(info["arms"]) == ARMS, (s, "five arms"))
        for arm, v in info["arms"].items():
            verify(
                v["label"] == info["reference"][arm]
                and v["control"]["pass_all"]
                and set(v["seeds"]) == set(map(str, SEEDS))
                and all(max(p["replay"].values()) <= ATOL for p in v["seeds"].values()),
                (s, arm, "B11 physical/replay checks"),
            )
    return r, marker["run"]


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
        and args.archive.resolve() == (args.root / archive.BASE / "archive").resolve()
        and args.output.resolve() == (args.root / BASE / "cache").resolve(),
        "B11 registered scope",
    )
    physical, digest, data, jobs, weights = read_inputs(args, ident)
    record = dict(
        **ids,
        format=1,
        protocol=PROTOCOL,
        source=scripts(SOURCES),
        runtime=ident,
        environment=ENV,
        archive=digest,
        sites=physical["sites"],
        arms=list(ARMS),
        seeds=list(SEEDS),
        checkpoints={str(seed): r["checkpoint"] for seed, (_, r, _) in jobs.items()},
        old_jobs={str(seed): proof for seed, (_, _, proof) in jobs.items()},
        builds={},
        receipts={},
    )
    kernels = dict(
        model=old.Kernel(rooted_boundary.prescribed, "old", record["builds"]),
        single=old.Kernel(rooted_boundary.prescribed, "single", record["builds"]),
        c3=old.Kernel(evaluate_days, "daily_C3_map", record["builds"]),
    )
    args.output.mkdir(parents=True, exist_ok=False)
    current = {}
    try:
        initialize_files(args.output)
        ordered = [PILOT] + [s for s in physical["sites"] if s != PILOT]
        for i, site in enumerate(ordered):
            proof = {}
            record["receipts"][site] = proof
            archive_site(args, physical, data, jobs, weights, kernels, site, proof, current)
            if i == 0:
                write(args.output / "pilot.json", proof)
                record["pilot"] = sha(args.output / "pilot.json")
            record.update(
                cpu_s=process_time() - c, wall_s=perf_counter() - t, peak_mib=proc.memory_info().peak_wset / 2**20
            )
            verify(proc.cpu_affinity() == [CPU], "B11 CPU affinity")
            write(args.output / "run.json", record)
            print("site", i + 1, site, record["cpu_s"], record["peak_mib"], flush=True)
        record["files"] = fingerprint(args.output)
        verify(
            record["source"] == scripts(SOURCES)
            and sha(PLAN) == PROTOCOL
            and sha(args.archive / "run.json") == digest
            and all(sha(p / "run.json") == d for p, _, d in jobs.values())
            and trace.inputs(args.root, ident).evidence == data.evidence,
            "B11 source or input changed",
        )
        record.update(
            cpu_s=process_time() - c, wall_s=perf_counter() - t, peak_mib=proc.memory_info().peak_wset / 2**20
        )
        write(args.output / "run.json", record)
    except Exception as exc:
        write(
            args.output / "failure.json",
            dict(
                current=current,
                reason=repr(exc),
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
        dict(run=sha(args.output / "run.json"), sites=N_SITES, arms=N_SITES * len(ARMS), seeds=list(SEEDS)),
    )
    print("complete", sealed(args.output)[1], record["cpu_s"], record["peak_mib"], flush=True)


if __name__ == "__main__":
    run(cli)
