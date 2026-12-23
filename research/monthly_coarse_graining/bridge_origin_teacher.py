"""D1. Clock-zero physical training data, with the two probe arms kept separate."""

import argparse
import json
import traceback
from pathlib import Path
from time import perf_counter, process_time

import numpy as np

from . import bridge_cold_input, compact_run, daily_fit, daily_labels
from . import bridge_cold_native as native
from . import compact_package as pkg
from .delivery_capture import sha, verify
from .fit_horizon import write
from .fit_water import identity, scripts
from .memory_inputs import runtime

HOME = native.BASE / "bridge_644ca7bf"
OUT = HOME / "origin25"
PROTOCOL = "d5fa70a3e528f8354dc5340e2a585d98a63766a7505e02bbb00437280726c21e"
FROZEN = "acceba45dd724c6695cf4b2b10b4cdef532434de8efdd3a43f1979bd98be0f16"
GATE = "c58c0595d33999f9751b7a322e1dad891e44bfc438818616a0a4550e2dfcab8c"
PROBES = ("mixed_lo", "mixed_hi")
CUTOFF = 438000
SOURCES = (
    *pkg.SOURCES,
    *bridge_cold_input.SOURCE,
    "compact_run",
    "daily_labels",
    "daily_fit",
    "daily_run",
    "daily_boundary",
    "bridge_cold_audit",
    "bridge_cold_model",
    "bridge_cold_run",
    "bridge_origin_labels",
    "bridge_origin_teacher",
)


def verified(path, digest):
    data = path.read_bytes()
    verify(sha(data) == digest, str(path))
    return data


def locked(site):
    verify(site in native.SITES, "development sites only")
    verified(Path(__file__).with_name("BRIDGE_ORIGIN_PROTOCOL.md"), PROTOCOL)
    raw = verified(Path(__file__).with_name("BRIDGE_COLD_MANIFEST.json"), FROZEN)
    return json.loads(raw)["stations"][site]


def origin(root, site):
    row = locked(site)
    folder = root / HOME / "cold1961" / site[:3]
    case = folder / ("input02" if site == native.SITES[0] else "input01")
    start, days, proof = bridge_cold_input.load(root, case, site, full=True)
    verify(proof == row["inputs"], "clock-zero source")
    np.testing.assert_array_equal(start["params"], [row["params"][k] for k in compact_run.PARAMS])
    np.testing.assert_array_equal(start["site"].arjv, row["params"]["ARJV"])
    return start, days, proof


def physical(root, site):
    from .bridge_cold_audit import sealed

    row = locked(site)
    folder = root / HOME / "cold1961" / site[:3] / "physical50_01"
    info, digest = sealed(folder)
    verify(digest == row["physical50"] and info["inputs"] == row["inputs"], "physical control")
    return pkg.read_npz(folder / "daily.npz", info["files"]["daily"])


def arm_spec(kind):
    verify(kind in ("train", "response"), "teacher kind")
    return (daily_fit.FIT_ARMS, 25) if kind == "train" else (PROBES, 6)


def prefix(days, clock, years):
    import jax

    verify(clock in (0, 35040) and 0 < years and clock + years * 17520 <= CUTOFF, "training cutoff")
    return jax.tree.map(np.copy, compact_run.interval(days, clock, 0, years * 365))


def compare(actual, expected):
    """A readout must not change any discrete output or the zero-GPP mask."""
    verify(actual.keys() == expected.keys() and actual, "control schema")
    peak = 0.0
    for k, v in expected.items():
        a = actual[k]
        verify(a.shape == v.shape and a.dtype == v.dtype, "control " + k)
        if v.dtype.kind == "f":
            np.testing.assert_allclose(a, v, rtol=0, atol=1e-8, equal_nan=False, err_msg=k)
            peak = max(peak, float(np.max(abs(a - v))))
        else:
            np.testing.assert_array_equal(a, v, err_msg=k)
        if k == "obs":
            np.testing.assert_array_equal(a[..., 0] == 0, v[..., 0] == 0)
    return dict(fields=len(actual), max_abs=peak)


def collect(start, days, arm, invoke, entry):
    import jax

    from . import bridge_cold_model, bridge_origin_labels

    site, initial, base, seed = (start[k] for k in ("site", "column", "params", "seed"))
    params = base * np.asarray(daily_labels.ARMS[arm])
    entry.update(parameters=params.tolist(), multipliers=daily_labels.ARMS[arm])
    args = (site, initial, params, seed, jax.tree.map(lambda v: v[0], days))
    reference, first, _ = invoke("reference", bridge_cold_model.physical_first, args)
    after_one, one = invoke("first", bridge_origin_labels.first, args)
    entry["first_control"] = compare(
        pkg.flatten(dict(state=after_one, daily=one[0])), pkg.flatten(dict(state=reference, daily=first))
    )
    state = after_one
    blocks = [jax.tree.map(lambda v: np.asarray(v)[None], one)]
    for stop in range(365, len(days.end_clock) + 1, 365):
        begin = max(1, stop - 365)
        verify(int(state.clock) == 48 * begin, "carry input")
        part = jax.tree.map(lambda v: v[begin:stop], days)
        state, pair = invoke(str(stop - begin), daily_labels.simulate, (site, state, params, part))
        verify(int(state.clock) == 48 * stop, "carry output")
        blocks.append(jax.device_get(pair))
        if stop == 365 or stop % (10 * 365) == 0:
            print(arm, 1960 + stop // 365, np.asarray(pair[0].obs[-1, 2:4]), flush=True)
    daily, labels = jax.tree.map(lambda *xs: np.concatenate(xs), *blocks)
    z = pkg.flatten(daily)
    verify(not (z.keys() & labels.keys()), "label collision")
    z.update(labels)
    entry["audit"] = bridge_origin_labels.audit(
        z, np.asarray(days.end_clock), *jax.device_get((initial, after_one, state, seed))
    )
    return z, tuple(pkg.flatten(daily))


def run(args):
    t0, c0 = perf_counter(), process_time()
    args.output.mkdir(parents=True, exist_ok=False)
    report = dict(site=args.site, kind=args.kind, protocol=PROTOCOL, frozen=FROZEN, builds={}, arms={})
    try:
        proc, ident = runtime(args)
        import jax

        names, years = arm_spec(args.kind)
        report.update(identity(args), runtime=ident, source=scripts(SOURCES), years=years, gate=GATE)
        verify(report["physics"] == native.PHYSICS, "physical source")
        verify(json.loads(verified(args.root / OUT / "runtime03/runtime.json", GATE))["passed"], "synthetic gate")
        start, days, proof = origin(args.root, args.site)
        part = prefix(days, 0, years)
        del days
        report.update(
            inputs=proof,
            params=start["params"].tolist(),
            arjv=float(start["site"].arjv),
            parameter_axes=compact_run.PARAMS,
            last_clock=int(part.end_clock[-1]),
        )
        write(args.output / "inputs.json", report)
        device = jax.block_until_ready(jax.device_put((start, part)))
        compiled = {}

        def invoke(key, fn, values):
            if key not in compiled:
                compiled[key], report["builds"][key] = compact_run.compile_checked(fn, *values)
            y, timing = compact_run.execute(compiled[key], *values)
            entry["calls"].append(dict(kernel=key, clock=int(y[0].clock), **timing))
            return y

        for name in names:
            entry = report["arms"][name] = dict(calls=[])
            z, daily_keys = collect(*device, name, invoke, entry)
            daily = {k: z[k] for k in daily_keys}
            if name == "base":
                old = physical(args.root, args.site)
                entry["prefix_control"] = compare(daily, {k: v[: years * 365] for k, v in old.items()})
            if args.kind == "train":
                sample = daily_fit.sample(start["site"], start["column"], part, z)
                verify(all(np.isfinite(v).all() for v in jax.tree.leaves(sample)), "finite sample")
                del sample
            else:
                z = daily
            path = args.output / (name + ".npz")
            entry["sha"] = pkg.save_npz(path, z)
            backed = pkg.read_npz(path, entry["sha"])
            verify(backed.keys() == z.keys(), "archive schema")
            for k in z:
                np.testing.assert_array_equal(backed[k], z[k], err_msg=k)
            del backed, z, daily
            entry.update(size=path.stat().st_size, simulate_s=sum(t["wall_s"] for t in entry["calls"]))
            report.update(
                peak_mib=proc.memory_info().peak_wset / 2**20, wall_s=perf_counter() - t0, cpu_s=process_time() - c0
            )
            write(args.output / "run.json", report)
            print(args.site, name, entry.get("prefix_control"), entry["simulate_s"], report["wall_s"], flush=True)
        verify(report["source"] == scripts(SOURCES), "teacher source changed")
        write(args.output / "complete.json", dict(report=sha((args.output / "run.json").read_bytes())))
    except Exception:
        report.update(error=traceback.format_exc(), wall_s=perf_counter() - t0, cpu_s=process_time() - c0)
        write(args.output / "failure.json", report)
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("root", "cache", "output"):
        parser.add_argument("--" + arg, type=Path, required=True)
    parser.add_argument("--cpu", type=int, required=True)
    parser.add_argument("--site", choices=native.SITES, required=True)
    parser.add_argument("--kind", choices=("train", "response"), required=True)
    run(parser.parse_args())
