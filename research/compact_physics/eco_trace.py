"""Cold inlets and daily states for locating an observed discrepancy. No teacher output."""

import jax
import jax.numpy as jnp
import numpy as np

from research.monthly_coarse_graining import compact_package as pkg
from research.monthly_coarse_graining import compact_run
from research.monthly_coarse_graining import teacher50_store as store
from research.monthly_coarse_graining.delivery_capture import verify

from . import eco_case as ec
from . import experiment, native_check, phase_scan


def advance(q, start, first, tail):
    """Only add observation to the original two-year scan. Retain every midnight."""
    site, params = start["site"], start["params"] * q
    after, (one, *_) = phase_scan.first(site, start["state"], params, start["seed"], first)

    def day(state, air):
        end, (daily, _, _, detail, _) = phase_scan.advance(site, state, params, air, observe=True)
        return end, (end, daily, detail)

    _, (states, daily, detail) = jax.lax.scan(day, after, tail)

    def both(a, b):
        return jnp.concatenate((a[None], b))

    return jax.tree.map(both, after, states), jax.tree.map(both, one, daily), detail


def real_leaves(tree):
    # Tangents of discrete leaves are float0. Never claim that they are measured real sensitivities.
    return jax.tree.map(lambda v: v if jnp.issubdtype(v.dtype, jnp.floating) else {}, tree)


def tangent(v, *inputs):
    return jax.jvp(lambda q: real_leaves(advance(q, *inputs)), (jnp.ones(4),), (v,))


def pack(states, daily, detail):
    # Using prefix names from the public Compact packets preserves phase and stock identity.
    return pkg.flatten(dict(states=states, daily=daily, half=detail))


def select(arrays, keep):
    return {k: v[keep - 2] if k.startswith("half.") else v for k, v in arrays.items()}


def positions(state, tangent, minus, plus, h):
    """Peak central differences of individual observables. First diagnostic crossing dates only."""
    table = {}
    for k, jvp in tangent.items():
        a, b = minus[k], plus[k]
        offset = 2 if k.startswith("half.") else 1
        delta = abs((b - a) / (2 * h) - jvp)
        center = abs((b + a) / 2 - state[k])
        day = np.max(delta.reshape(len(a), -1), axis=1)
        idx = np.flatnonzero(day > 1e-3)
        table[k] = [
            int(idx[0] + offset) if len(idx) else None,
            int(day.argmax() + offset),
            float(day.max()),
            float(center.max()),
        ]
    return table


def windows(folder, sweep, row, protocol):
    # Locate intervals in the independent, uninstrumented sweep. Keep all daily states.
    select_days = set(range(2, 29))
    for axis in row["focus"]:
        source = sweep["axes"][axis]
        jvp = pkg.read_npz(folder / f"{axis}.npz", source["tangent"])["jvp"]
        for r in source["probes"]:
            if r["h"] not in protocol["original_h"]:
                continue
            h = r["h"]
            minus, plus = pkg.read_npz(folder / f"{axis}-{h:g}.npz", r["sha"])["obs"]
            delta = abs(jvp - (plus - minus) / (2 * h)).max(axis=1)
            for threshold in (1e-4, 1e-3, 1e-2, 1e-1):
                crossed = np.flatnonzero(delta > threshold)
                if len(crossed):
                    d = int(crossed[0] + 1)
                    select_days.update(range(max(2, d - 5), min(731, d + 3)))
    return np.array(sorted(select_days))


def run(args, record):
    """Reproduce the signed, unobserved trajectory before attributing a change."""
    protocol, row, _, start, met = ec.prepare(args, record)
    folder, sweep = native_check.linked(args, args.candidate)
    verify(
        sweep["files"] == row["files"]
        and sweep["site"] == args.case
        and sweep["protocol"] == protocol["version"]
        and sweep["runtime"] == record["runtime"]
        and sweep["physics"] == record["physics"]
        and not sweep["frozen_base"]["bits_changed"],
        "unmatched cold sweep",
    )
    inputs = ec.device(start, jax.tree.map(lambda a: a[0], met), compact_run.interval(met, 48, 1, 729))
    invoke = ec.execute(record)
    keep = windows(folder, sweep, row, protocol)
    record.update(
        through=1962,
        last_clock=35040,
        sweep=args.candidate,
        controls={},
        files_by_call={},
        points={},
        half_days=keep.tolist(),
    )

    def save(label, data):
        record["files_by_call"][label] = store.saved(args.output / (label + ".npz"), select(data, keep))

    def plain(q, label, ref):
        data = pack(*invoke("advance", advance, label, jax.device_put(q), *inputs))
        np.testing.assert_array_equal(data["daily.clock"], 48 * np.arange(1, 731))
        record["controls"][label] = ec.zero(data["daily.obs"], ref)
        np.testing.assert_allclose(data["daily.obs"], ref, atol=2e-9, rtol=1e-10)
        save(label, data)
        return data

    base = plain(np.ones(4), "base", pkg.read_npz(folder / "base.npz", sweep["base"])["obs"])
    for axis in row["focus"]:
        v = np.eye(4)[compact_run.PARAMS.index(axis)]
        old = sweep["axes"][axis]
        ref = pkg.read_npz(folder / f"{axis}.npz", old["tangent"])
        primal, derivative = invoke("tangent", tangent, axis, jax.device_put(v), *inputs)
        deriv = pack(*derivative)
        for key, val in (("primal", primal[1].obs), ("jvp", deriv["daily.obs"])):
            record["controls"][axis + "_" + key] = ec.zero(val, ref[key])
            np.testing.assert_allclose(val, ref[key], atol=2e-9, rtol=1e-10)
        save(axis, deriv)
        # A JVP can have a slightly different primal on CPU. Keep its real state
        # together with the tangent for a faithful chain-rule replay.
        save(axis + "-primal", pkg.flatten(dict(states=primal[0], daily=primal[1])))
        del primal, derivative
        for h in protocol["original_h"]:
            name = f"{axis}-{h:g}"
            token = next(r["sha"] for r in old["probes"] if r["h"] == h)
            pair = pkg.read_npz(folder / (name + ".npz"), token)["obs"]
            minus = plain(1 - h * v, name + "-minus", pair[0])
            plus = plain(1 + h * v, name + "-plus", pair[1])
            table = record["points"][name] = positions(base, deriv, minus, plus, h)
            print(name, {k: table[k][:3] for k in ("half.gpp", "half.mc", "half.surface", "daily.obs")}, flush=True)
            del minus, plus


if __name__ == "__main__":
    experiment.execute(run, cases=ec.CASES, candidate=True)
