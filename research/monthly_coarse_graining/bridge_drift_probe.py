"""Fixed B14b coupled trajectories under registered B19b information interventions."""

import argparse
import os
from pathlib import Path
from time import perf_counter, process_time
from typing import NamedTuple

ENV = dict(
    PJRT_NPROC="1",
    JAX_ENABLE_X64="1",
    JAX_PLATFORMS="cpu",
    OPENBLAS_NUM_THREADS="1",
    OMP_NUM_THREADS="1",
    MKL_NUM_THREADS="1",
)


def options(report=False):
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "cache", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--cpu", type=int, required=True)
    if not report:
        parser.add_argument("--pilot", action="store_true")
        parser.add_argument("--seed", type=int, choices=(43, 71), required=True)
    args = parser.parse_args()
    import psutil

    psutil.Process().cpu_affinity([args.cpu])
    os.environ.update(ENV)
    return args


if __name__ == "__main__":
    cli = options()

# ruff: noqa: E402
import jax
import jax.numpy as jnp
import numpy as np

from . import bridge_flux_eval as old
from . import bridge_flux_fit as fit
from .compact_audit import array_sha, read_json, sha
from .delivery_capture import verify
from .fit_horizon import write
from .fit_water import identity, scripts
from .memory_inputs import runtime

e, b = old.e, old.b
PLAN = Path(__file__).with_name("BRIDGE_DRIFT_PROTOCOL.md")
PROTOCOL = "f96c32fa410b6509a78dfe47e125c39d49970b5deaa6e11201b49ae0958a621a"
REFERENCE = "0fb8020d8d76a31ab6fe2526c6f5a68abba47d88240912a9e154f4716d2c4929"
BASE = b.BASE.parent / "drift"
SOURCES = (*old.source_files(), "bridge_drift_probe")
# Index bits 0,1,2 select soil nodes, root weights, and the paired h/us respectively.
CASES = ("free", "mc", "roots", "mc_roots", "supply", "mc_supply", "roots_supply", "day", "dark_off", "known_take")
DAILY = (
    "lit_steps",
    "h_abs",
    "h_error",
    "response_abs",
    "zero_abs",
    "store_error",
    "root_miss",
    "u_abs",
    "u_dark_abs",
    "u_negative",
    "u_when_zero_abs",
    "u_error_abs",
    "u_daily_error",
    "u_bias",
    "true_u_abs",
    "true_u_dark_abs",
    "true_u_negative",
    "u_dark_bias",
    "u_dark_negative",
)
TOL = 1e-8


class Trace(NamedTuple):
    h: object
    mc: object
    roots: object
    end_us: object
    memory_end: object
    take: object
    daily_u: object


def switches(name):
    i = CASES.index(name)
    return np.asarray([i < 8 and i & (1 << bit) != 0 for bit in range(3)] + [i == 8, i == 9], bool)


def replace(old_state, known, flags):
    """Keep both components of entering supply together, including across a year reset."""
    return b.State(
        jnp.where(flags[0], known.mc, old_state.mc),
        jnp.where(flags[1], known.roots, old_state.roots),
        jnp.where(flags[2], known.h, old_state.h),
        old_state.memory,
        jnp.where(flags[2], known.us, old_state.us),
    )


def demand_for(raw, solar, total, flags):
    gated = jnp.where(flags[3] & (solar <= e.GATE), 0.0, raw)
    return jnp.where(flags[4], total, gated)


def rollout(p, dz, code, plant, initial, reset, known, swdown, physical_total, flags):
    def advance(state, daily):
        item, veg, reference, solar, total = daily
        current = replace(state, reference, flags)
        # Use only the pre-routing proposal and the independent GRU update.
        # XLA can eliminate the original unused route. Reapply the same b.integrate below.
        nxt, model = b.decode(p, dz, item, veg, current, reset, True)
        t = demand_for(model.demand, solar, total, flags)
        roots = jnp.where(veg[-1] > 0, reset, current.roots)
        (mc, weights, end_us), (_, h, _, _, _, take, _) = b.integrate(
            dz, roots, current.mc, current.us, model.anchor, model.water.node_wet, model.q, t, model.gain, True
        )
        updated = b.State(mc, weights, h[-1], nxt.memory, end_us)
        return updated, Trace(h, mc, weights, end_us, nxt.memory, take.sum(-1), take.sum(0))

    return jax.lax.scan(advance, initial, (code, plant, known, swdown, physical_total))[1]


def arrival(root, seed, pilot):
    return Path(root) / BASE / ("pilot" if pilot else "probe") / str(seed)


def source(root, ident, seed):
    folder = root / b.BASE / "report"
    reference = read_json(folder / "run.json", REFERENCE)
    verify(read_json(folder / "complete.json") == dict(run=REFERENCE), "B14b reference seal")
    directory, soil, soil_sha, _, nodes_sha, _, flux_sha, labels, labels_sha = old.sources(root, ident)
    meta, train_sha, weights = fit.verified(root, "coupled", seed)
    predictions = root / b.BASE / "eval/coupled" / str(seed)
    job, job_sha = old.sealed(predictions)
    times = dict(archive=soil_sha, nodes=nodes_sha, flux=flux_sha, labels=labels_sha)
    verify(
        job_sha == reference["jobs"]["coupled/" + str(seed)]["report"]
        and all(reference[k] == job[k] == v for k, v in times.items())
        and meta["archive"] == soil_sha
        and meta["labels"] == labels_sha
        and meta["nodes"] == nodes_sha
        and meta["runtime"] == reference["runtime"] == job["runtime"] == ident
        and job["sites"] == soil["sites"] == meta["sites"]
        and job["failures"] == 0
        and len(job["sites"]) == 58
        and job["seed"] == seed
        and job["mode"] == "coupled"
        and job["checkpoint"] == dict(report=train_sha, **meta["epochs"][-1]["checkpoint"])
        and meta["dz"] == job["dz"],
        "B19b frozen inputs",
    )
    proof = dict(
        **times, training=train_sha, original=job_sha, checkpoint=job["checkpoint"], report=REFERENCE, dz=job["dz"]
    )
    return proof, (directory, soil, labels, predictions, job, weights)


def validate_trace(y):
    n = y.h.shape[0]
    for k, v in y._asdict().items():
        width = 48 if k in ("h", "take") else (b.HIDDEN if k == "memory_end" else 11)
        verify(v.shape == (n, width) and v.dtype == np.float64 and np.isfinite(v).all(), ("B19b", k))
    verify(
        (y.roots >= 0).all() and (y.end_us >= 0).all() and (y.h >= 0).all() and (y.h <= 1 + TOL).all(), "B19b support"
    )
    np.testing.assert_allclose(y.h[:, -1], y.end_us.sum(-1), atol=TOL, rtol=0)
    np.testing.assert_allclose(y.daily_u.sum(-1), y.take.sum(-1), atol=TOL, rtol=0)


def original_check(folder, attempt, name, arm, y):
    verify(attempt["status"] == "ok" and name in ("day", "free"), "B19b reference trajectory")
    errors = {}
    for key, fields, suffix in (
        ("raw", ("h", "roots", "mc", "memory_end"), ".npz"),
        ("flux_raw", ("end_us", "daily_u"), "-flux.npz"),
    ):
        info = attempt[key]
        path = folder / (name + "-" + arm + suffix)
        verify(
            path.name == info["file"] and path.stat().st_size == info["bytes"] and sha(path) == info["sha"],
            "B19b reference packet",
        )
        with np.load(path, allow_pickle=False) as ref:
            for field in fields:
                a, v = ref[field], getattr(y, field)
                verify(a.shape == v.shape and a.dtype == v.dtype, field)
                errors[field] = float(np.max(abs(a - v)))
                if field in ("roots", "h"):
                    floor = 0.0 if field == "roots" else e.GATE
                    np.testing.assert_array_equal(a > floor, v > floor)
                verify(errors[field] <= TOL, (name, field, errors[field]))
    return dict(max_abs=max(errors.values()), errors=errors, discrete=True)


def daily_packet(light, swdown, expected, predicted, water, width, base):
    """Sum within days, leaving the lit-step denominator intact for every window."""
    h = predicted.h - expected.h
    if base is None:
        response = np.zeros_like(h)
        zero = np.zeros_like(h)
    else:
        true_h, own_h = base
        zero = expected.h - true_h
        response = predicted.h - own_h - zero
    take = predicted.take
    error = take - water
    dark = swdown <= e.GATE
    values = (
        light.sum(1),
        (abs(h) * light).sum(1),
        (h * light).sum(1),
        (abs(response) * light).sum(1),
        (abs(zero) * light).sum(1),
        (predicted.mc - expected.mc) @ width,
        ((predicted.roots > 0) != (expected.roots > 0)).any(1),
        abs(take).sum(1),
        (abs(take) * dark).sum(1),
        -np.minimum(take, 0).sum(1),
        (abs(take) * (water == 0)).sum(1),
        abs(error).sum(1),
        abs(error.sum(1)),
        error.sum(1),
        abs(water).sum(1),
        (abs(water) * dark).sum(1),
        -np.minimum(water, 0).sum(1),
        (error * dark).sum(1),
        -(np.minimum(take, 0) * dark).sum(1),
    )
    result = np.stack(values, axis=1)
    verify(result.shape == (len(h), len(DAILY)) and np.isfinite(result).all(), "B19b daily record")
    return result


def site_run(folder, site, i, source_data, inputs, labels, encoder, simulate, p, norm, dz):
    _, soil, _, predictions, job, _ = source_data
    prior = read_json(predictions / site / "site.json", job["receipts"][site])
    verify(prior["site"] == site and prior["case"] == soil["receipts"][site]["case"], "B19b site")
    swdown = inputs["swdown"]
    light = e.next_light(swdown)
    width = old.thickness(dz)
    code, timing = encoder(p, norm, inputs["weather"])
    reset = inputs["reset"]
    reference = {}
    records = {}
    first_days = {}
    for j, arm in enumerate(b.ARMS):
        plant = inputs["plant"][j]
        teacher_us = np.array(labels["us"][i, j])
        water = labels["u"][i, j].sum(-1)
        target = e.site_target(inputs, j)
        initial = old.initial_state(inputs, teacher_us)
        known = old.teacher_state(initial, target, teacher_us)
        for x, y in zip((initial.mc, initial.roots, initial.h, initial.us), known, strict=True):
            np.testing.assert_array_equal(x, y[0])
        attempts = {}
        moments = {}
        for name in CASES:
            result, elapsed = simulate(p, dz, code, plant, initial, reset, known, swdown, water, switches(name))
            out = jax.device_get(result)
            del result
            validate_trace(out)
            control = {}
            if name in ("free", "day"):
                control = original_check(predictions / site, prior["conditions"][name][arm], name, arm, out)
            if name == "free":
                first_days[arm] = tuple(np.copy(x[0]) for x in out)
            if name in CASES[:8]:
                for x, y in zip(out, first_days[arm], strict=True):
                    np.testing.assert_array_equal(x[0], y)
            if name == "dark_off":
                verify(not np.any(out.take[swdown <= e.GATE]), "B19b dark demand")
            if name == "known_take":
                # Total is redistributed with the simulated support; unavailable uptake stays zero.
                diff = np.minimum(abs(out.take), abs(out.take - water))
                verify(np.max(diff) <= TOL, "B19b physical demand")
            moments[name] = daily_packet(light, swdown, target, out, water, width, reference.get(name))
            attempts[name] = dict(
                execution=elapsed, control=control, digest={key: array_sha(x) for key, x in out._asdict().items()}
            )
            if arm == "base":
                reference[name] = (target.h, np.copy(out.h))
            del out
        packet = e.save_payload(folder / (arm + ".npz"), moments)
        records[arm] = dict(packet=packet, attempts=attempts)
    return dict(site=site, original=job["receipts"][site], encode=timing, arms=records)


def sealed(path, seed, pilot, proof, ident, sites):
    seal = read_json(path / "complete.json")
    record = read_json(path / "run.json", seal["run"])
    n = len(sites) * len(b.ARMS) * len(CASES)
    verify(
        seal == dict(run=seal["run"], sites=len(sites), attempts=n)
        and not (path / "failure.json").exists()
        and record["runtime"] == ident
        and record["seed"] == seed
        and record["pilot"] == pilot
        and record["protocol"] == sha(PLAN) == PROTOCOL
        and record["proof"] == proof
        and record["cases"] == list(CASES)
        and record["daily"] == list(DAILY)
        and record["source"] == scripts(SOURCES)
        and record["environment"] == ENV
        and tuple(record["arms"]) == b.ARMS
        and record["sites"] == list(record["receipts"]) == list(sites),
        "B19b sealed run",
    )
    return record, seal["run"]


def run(args):
    start, cpu = perf_counter(), process_time()
    proc, ident = runtime(args)
    ids = identity(args)
    old.parent.trace.batch_parents.check_runtime(args, ids)
    seed = args.seed
    folder = args.output
    verify(
        all(os.getenv(k) == v for k, v in ENV.items())
        and sha(PLAN) == PROTOCOL
        and folder.resolve() == arrival(args.root, seed, args.pilot).resolve(),
        "B19b run",
    )
    proof, bundle = source(args.root, ident, seed)
    archive, soil, labels, _, _, weights = bundle
    sites = [e.PILOT_SITE] if args.pilot else soil["sites"]
    pilot = None
    if not args.pilot:
        _, pilot = sealed(arrival(args.root, seed, True), seed, True, proof, ident, [e.PILOT_SITE])
    dz = np.asarray(proof["dz"], dtype=np.float64)
    p, norm = jax.device_put((weights, b.day.normalization(soil)))
    record = dict(
        **ids,
        seed=seed,
        pilot=args.pilot,
        prior=pilot,
        sites=sites,
        proof=proof,
        environment=ENV,
        runtime=ident,
        source=scripts(SOURCES),
        protocol=PROTOCOL,
        arms=list(b.ARMS),
        cases=list(CASES),
        daily=list(DAILY),
        builds={},
        receipts={},
    )
    encoder = e.Kernel(b.encode, "weather", record["builds"])
    simulate = e.Kernel(rollout, "intervention", record["builds"])
    stamps = {p: p.stat().st_mtime_ns for d in (archive, args.root / b.BASE / "labels") for p in d.glob("*.npy")}
    for m in old.archive.arrays(archive, soil).values():
        old.archive.close_mapping(m)
    maps = old.labels.arrays(args.root, labels)

    def save():
        memory = proc.memory_info()
        record.update(
            cpu_s=process_time() - cpu,
            wall_s=perf_counter() - start,
            peak_mib=memory.peak_wset / 2**20,
            peak_private_mib=memory.peak_pagefile / 2**20,
        )
        write(folder / "run.json", record)

    site = None
    try:
        folder.mkdir(parents=True, exist_ok=False)
        save()
        try:
            for site in sites:
                t, c = perf_counter(), process_time()
                i = soil["sites"].index(site)
                path = folder / site
                path.mkdir()
                inputs = e.read_site(archive, soil, i)
                ticket = site_run(path, site, i, bundle, inputs, maps, encoder, simulate, p, norm, dz)
                del inputs
                ticket.update(cpu_s=process_time() - c, wall_s=perf_counter() - t)
                write(path / "site.json", ticket)
                record["receipts"][site] = sha(path / "site.json")
                save()
                verify(proc.cpu_affinity() == [args.cpu], "B19b affinity")
                print(
                    seed,
                    len(record["receipts"]),
                    site,
                    round(record["cpu_s"], 1),
                    round(record["peak_private_mib"], 1),
                    flush=True,
                )
            verify(
                all(p.stat().st_mtime_ns == t for p, t in stamps.items())
                and scripts(SOURCES) == record["source"]
                and sha(PLAN) == PROTOCOL
                and source(args.root, ident, seed)[0] == proof,
                "B19b changed input",
            )
            save()
            write(
                folder / "complete.json",
                dict(run=sha(folder / "run.json"), sites=len(sites), attempts=len(sites) * len(b.ARMS) * len(CASES)),
            )
            print("complete", sealed(folder, seed, args.pilot, proof, ident, sites)[1], record["cpu_s"], flush=True)
        except Exception as exc:
            write(
                folder / "failure.json",
                dict(site=site, reason=repr(exc), cpu_s=process_time() - cpu, wall_s=perf_counter() - start),
            )
            raise
    finally:
        for m in maps.values():
            old.archive.close_mapping(m)


if __name__ == "__main__":
    run(cli)
