"""Source-preserving packed-prefix dynamic uptake for one 48-step USDA2 day."""

import jax
import jax.numpy as jnp
import numpy as np

from .root_replay import PCENT, _step

STEPS = 48
LAYERS = 11
MARGINAL_STRESS = 2.0**-20


def _ordered(entering, wet, amount):
    """The source recurrence, independent of the decoder's dispatch choice."""
    profile = jnp.where(wet > 0.0, amount, 0.0)

    def step(roots, rows):
        values, logits = rows
        new, (h, g) = _step(roots, values)
        gate = jnp.max(jnp.where(roots != 0.0, logits, -jnp.inf))
        return new, (h, g, gate)

    last, (h, g, gate) = jax.lax.scan(step, entering, (profile, wet))
    return last, h, g, gate, profile


def _hazard(profile, stress):
    """A normalizing division can erase tiny positive support at the floating boundary."""
    # Every candidate is bounded by one and there are eleven layers. The
    # power-of-two margin guarantees a normal positive quotient when an
    # active candidate is outside the guard. Inspect the bit pattern even
    # when a backend comparison would flush a positive subnormal to zero.
    tiny_bits = jax.lax.bitcast_convert_type(jnp.asarray(16 * np.finfo(np.float64).tiny), jnp.uint64)
    marginal_bits = jax.lax.bitcast_convert_type(jnp.asarray(MARGINAL_STRESS), jnp.uint64)

    def small(a, limit):
        bits = jax.lax.bitcast_convert_type(a, jnp.uint64)
        return jnp.any((bits > 0) & (bits < limit))

    # In a marginally wet layer, the native quotient-rule AD can subtract
    # O(1/stress) terms. Use its original evaluation order there as well as
    # near the subnormal support boundary. This is an execution choice;
    # the native stress and positive-total tests remain unchanged.
    return small(profile, tiny_bits) | small(stress, marginal_bits) | jnp.any(~jnp.isfinite(stress))


def _packed(entering, wet, profile, stress):
    # Each root layer has a 48-bit wet/dry code, with the earliest step
    # occupying the highest bit. The winning code is selected only among
    # the entering roots. Matching prefixes give the surviving support.
    shift = jnp.arange(STEPS - 1, -1, -1, dtype=jnp.int64)
    support = entering != 0.0
    # Use the actual clipped stress, not the wet logit: a positive logit can
    # accompany an exactly zero amount, and the top layer is stress-free.
    bits = ((stress > 0.0).astype(jnp.int64) << shift[:, None]).sum(axis=0)
    winner = jnp.maximum(jnp.max(jnp.where(support, bits, -1)), 0)
    entering_prefix = shift + 1
    active = support[None, :] & ((bits[None, :] >> entering_prefix[:, None]) == (winner >> entering_prefix[:, None]))
    candidate = jnp.where(active, stress, 0.0)
    total = candidate.sum(axis=1, keepdims=True)
    normalized = candidate / jnp.where(total > 0.0, total, 1.0)

    # Prefix trailing-zero count is the time since the most recent positive
    # update. Isolate its least significant set bit and use the integer
    # leading-zero count. Prefix zero means retain the original entering roots.
    prefix = winner >> shift
    low_bit = prefix & (-prefix)
    elapsed = 63 - jax.lax.clz(low_bit)
    row = jnp.where(prefix > 0, jnp.arange(STEPS, dtype=jnp.int64) - elapsed + 1, 0)
    weights = jnp.concatenate((entering[None, :], normalized), axis=0)[row]
    h = jnp.sum(weights * stress, axis=1)
    g = jnp.sum(weights * profile, axis=1)
    gate = jnp.max(jnp.where(active, wet, -jnp.inf), axis=1)
    return weights[-1], h, g, gate, profile


def uptake(entering, wet, amount):
    """Match rooted_boundary.uptake, retaining exact discrete support and dry fallback.

    Normal finite x64 days use a packed lexicographic-prefix calculation.
    If a tiny candidate may lose positive support during normalization, use
    the original ordered scan. Other shapes/precisions also use that scan.
    """
    entering, wet, amount = map(jnp.asarray, (entering, wet, amount))
    if (
        entering.shape != (LAYERS,)
        or wet.shape != (STEPS, LAYERS)
        or amount.shape != wet.shape
        or any(a.dtype != jnp.float64 for a in (entering, wet, amount))
        or not jax.config.x64_enabled
    ):
        return _ordered(entering, wet, amount)
    profile = jnp.where(wet > 0.0, amount, 0.0)
    stress = jnp.clip(profile / PCENT, 0.0, 1.0).at[:, 0].set(0.0)
    return jax.lax.cond(
        _hazard(profile, stress),
        lambda _: _ordered(entering, wet, amount),
        lambda _: _packed(entering, wet, profile, stress),
        operand=None,
    )


def trajectory(fn, initial, wet, amount, reset):
    """Daily outer recurrence, including each source annual reset."""

    def step(old, inputs):
        logits, values, first = inputs
        entering = jnp.where(first, initial, old)
        roots, h, g, gate, _ = fn(entering, logits, values)
        return roots, (roots, h, g, gate)

    return jax.lax.scan(jax.checkpoint(step), initial, (wet, amount, reset))[1]


def conditional(fn, entering, wet, amount):
    return jax.vmap(fn)(entering, wet, amount)


def difference(a, b, atol=1e-10, discrete=False):
    """Compare all values; optionally require exact equality of zero masks."""
    rows = []
    for x, y in zip(jax.tree.leaves(a), jax.tree.leaves(b), strict=True):
        x, y = np.asarray(x), np.asarray(y)
        np.testing.assert_array_equal(np.isfinite(x), np.isfinite(y))
        np.testing.assert_array_equal(np.isinf(x), np.isinf(y))
        np.testing.assert_array_equal(np.isnan(x), np.isnan(y))
        finite = np.isfinite(x)
        np.testing.assert_array_equal(x[~finite], y[~finite])
        gap = np.abs(x[finite] - y[finite])
        mx = float(gap.max(initial=0.0))
        if mx > atol:
            raise AssertionError(f"absolute discrepancy {mx} exceeds {atol}")
        if discrete:
            np.testing.assert_array_equal(x == 0.0, y == 0.0)
        scale = np.linalg.norm(x[finite])
        rows.append(
            dict(
                max_abs=mx,
                relative_l2=float(np.linalg.norm(gap) / scale) if scale else None,
                exact=bool(np.array_equal(x, y, equal_nan=True)),
                elements=int(x.size),
                nonfinite_elements=int((~finite).sum()),
            )
        )
    return rows


def guard_memory(proc):
    peak = proc.memory_info().peak_wset / 2**20
    if peak >= 1.5 * 1024:
        raise MemoryError(f"1.5 GiB packed root audit limit ({peak:.2f} MiB)")
    return peak


def physical_comparison(values, entering, old, new):
    from .root_replay_check import evaluate

    result = difference(old, new, discrete=True)
    np.testing.assert_array_equal(old[1] > 1e-8, new[1] > 1e-8)
    np.testing.assert_array_equal(old[3] > 0, new[3] > 0)
    if len(new) == 5:
        np.testing.assert_array_equal(new[4], values["shumdiag"])
    checks = evaluate(values, new[:3], entering)
    if any(v["over_atol"] for v in checks["metrics"].values()) or any(v["changes"] for v in checks["gates"].values()):
        raise AssertionError("original physical root replay gate")
    return dict(reference=result, physical=checks)


def logits(profile):
    """Deterministic positive/negative decoder logits for the archived physical profile."""
    magnitude = 0.5 + 0.03 * np.arange(LAYERS)
    return np.where(profile > 0.0, magnitude, -magnitude)


def derivative_work(fn, mode, is_day):
    def invoke(r, w, a, *tail):
        return fn(r, w, a) if is_day else fn(r, w, a, tail[0])

    if mode == "forward":
        return invoke

    def work(r, w, a, *tail):
        # The reset flags are discrete and must remain outside AD.
        rest = () if is_day else (tail[0],)
        linear = tail[-1]

        def call(x, y, z):
            return invoke(x, y, z, *rest)

        if mode == "jvp":
            return jax.jvp(call, (r, w, a), linear)
        return jax.vjp(call, r, w, a)[1](linear)

    return work


def benchmark(proc, datasets):
    """Paired warm synchronized timing of the actual day and six-year outer scan."""
    from functools import partial
    from time import perf_counter

    from . import rooted_boundary
    from .paired_cost import paired
    from .root_replay_check import compiled

    result = {}
    rng = np.random.default_rng(76129)
    for length in ("day", "six_year"):
        is_day = length == "day"
        result[length] = {}
        specs = {}
        for name, data in datasets.items():
            roots, wet, amount, reset = data
            if is_day:
                data = (roots, wet[0], amount[0])
                reference = rooted_boundary.uptake
                candidate = uptake
            else:
                reference = partial(trajectory, rooted_boundary.uptake)
                candidate = partial(trajectory, uptake)
            data = jax.device_put(data)
            tangents = jax.device_put(tuple(rng.normal(size=x.shape) * 0.01 for x in data[:3]))
            primal = jax.block_until_ready(jax.jit(reference)(*data))
            cotangent = jax.tree.map(lambda x: jax.device_put(rng.normal(size=x.shape) * 0.01), primal)
            specs[name] = (data, tangents, cotangent)
        for mode in ("forward", "jvp", "vjp"):
            result[length][mode] = {}
            executables = {}
            builds = {}
            for i, (name, (data, tangents, cotangent)) in enumerate(specs.items()):
                args = data if mode == "forward" else (*data, tangents if mode == "jvp" else cotangent)
                if i == 0:
                    for key, fn in (("scan", reference), ("packed", candidate)):
                        exe, compile_s = compiled(derivative_work(fn, mode, is_day), *args)
                        executables[key] = exe
                        builds[key] = dict(compile_s=compile_s, temp_bytes=exe.memory_analysis().temp_size_in_bytes)
                        guard_memory(proc)
                work = {key: (lambda f=exe: f(*args)) for key, exe in executables.items()}
                outputs = [jax.device_get(jax.block_until_ready(f())) for f in work.values()]
                checked = difference(*outputs)
                guard_memory(proc)
                inner = 1000 if is_day else 1
                start = perf_counter()
                timing = paired(work, 5, inner)
                result[length][mode][name] = dict(
                    check=checked,
                    timing=timing,
                    speedup=timing["scan"]["median_ms"] / timing["packed"]["median_ms"],
                    calls_per_repeat=inner,
                    wall_s=perf_counter() - start,
                )
                del outputs
                print(
                    length,
                    mode,
                    name,
                    "speedup",
                    result[length][mode][name]["speedup"],
                    "peak",
                    guard_memory(proc),
                    flush=True,
                )
            result[length][mode]["builds"] = builds
            del executables
            jax.clear_caches()
    return result


def edge_readbacks(proc):
    """Adversarial masks, saturation, positive-logit zero amount and numerical fallback."""
    from . import rooted_boundary

    rng = np.random.default_rng(21)
    roots = np.r_[0.0, np.ones(10) / 10]
    cases = {}
    wet = rng.normal(size=(STEPS, LAYERS))
    amount = rng.uniform(0.01, 1.0, wet.shape)
    wet[3:9] = -1.0
    amount[11:14] = 0.0
    amount[19:22] = 0.8
    cases["mixed_masks"] = (roots, wet, amount)
    cases["all_dry"] = (roots, -np.ones_like(wet), amount)
    cases["wet_ties"] = (roots, np.ones_like(wet), np.full_like(amount, 0.8))
    cases["absent_roots"] = (np.zeros(LAYERS), wet, amount)
    top = np.r_[0.1, 0.2, 0.3, 0.4, np.zeros(7)]
    water = np.zeros_like(amount)
    water[0, 0] = 0.45
    water[1, :4] = [0.4, 0.8, 0.0, 1.0]
    water[47, 3] = 0.5
    cases["top_and_late"] = (top, np.ones_like(wet), water)
    tiny = np.ones_like(amount) * 0.8
    tiny[0, 1] = np.finfo(np.float64).tiny
    tiny[1, 2] = np.nextafter(0.0, 1.0)
    cases["tiny_support"] = (roots, np.ones_like(wet), tiny)
    results = {}
    src, dst = jax.jit(rooted_boundary.uptake), jax.jit(uptake)
    for name, data in cases.items():
        ref, got = map(jax.device_get, (src(*data), dst(*data)))
        row = dict(forward=difference(ref, got, discrete=True))
        np.testing.assert_array_equal(ref[3] > 0, got[3] > 0)
        tangent = tuple(rng.normal(size=x.shape) * 0.01 for x in data)
        cotangent = tuple(rng.normal(size=x.shape) * 0.01 for x in got)
        # Tiny support may have a nonfinite native derivative. Its backward
        # fallback is checked against the same nonfinite masks and values.
        for mode, lin in (("jvp", tangent), ("vjp", cotangent)):
            results_by_arm = []
            for fn in (rooted_boundary.uptake, uptake):
                exe = jax.jit(derivative_work(fn, mode, True))
                results_by_arm.append(jax.device_get(exe(*data, lin)))
            row[mode] = difference(*results_by_arm)
        results[name] = row
        print("edge", name, "verified", guard_memory(proc), flush=True)
    return results


def run(args):
    import json
    import os
    from time import perf_counter

    from jax_orchidee.sechiba import hydrol

    from . import compact_package as package
    from . import rooted_boundary, shared_data
    from .compact_sites import file_sha
    from .delivery_capture import verify
    from .fit_horizon import write
    from .fit_water import identity, scripts
    from .paired_cost import pin
    from .root_replay_check import compiled, read_case

    proc = pin(args.cpu)
    verify(
        proc.cpu_affinity() == [22]
        and jax.config.x64_enabled
        and jax.default_backend() == "cpu"
        and os.getenv("PJRT_NPROC") == "1",
        "CPU22 x64 single process",
    )
    t = perf_counter()
    roster = shared_data.roster(args.compact / "panel", "train", 8)
    entries = [("109", None), ("359", None)] + [(r["site"], r) for r in roster["rows"]]
    args.output.mkdir(parents=True, exist_ok=False)
    record = dict(
        **identity(args),
        source=scripts(("packed_roots", "rooted_boundary", "root_replay", "root_replay_check")),
        roster=roster,
        cases={},
        atol=1e-10,
        hydrol=file_sha(hydrol.__file__),
        fortran=file_sha(args.root / "fortran_source/ORCHIDEE/src_sechiba/hydrol.f90"),
    )
    originals = (
        lambda r, w, a, z: trajectory(rooted_boundary.uptake, r, w, a, z),
        lambda r, w, a: conditional(rooted_boundary.uptake, r, w, a),
    )
    alternatives = (lambda r, w, a, z: trajectory(uptake, r, w, a, z), lambda r, w, a: conditional(uptake, r, w, a))
    exes = None
    performance = {}
    for site, row in entries:
        if row is not None and row["status"] != "admitted":
            record["cases"][site] = dict(status=row["status"], reason=row["reason"], receipt=row["receipt"])
            continue
        if row is None:
            case = args.compact / "cases" / site
            labels = args.compact / "daily/long" / site
        else:
            case = args.compact / "panel/cases" / site
            labels = args.compact / "panel/labels" / site
        meta = json.loads((labels / "run.json").read_bytes())
        verify(
            meta["source"] == scripts(package.SOURCES + ("compact_run",))
            and meta["script"] == scripts(("daily_labels",)),
            "physical label sources",
        )
        record["cases"][site] = {}
        for arm in ("base", "vc90", "vc110", "slow_minus", "slow_plus"):
            roots, z, proof = read_case(case, labels, arm)
            if row is not None:
                verify(
                    proof["case"] == row["case"]
                    and proof["label_manifest"] == row["report"]
                    and proof["arm_sha"] == row["arms"][arm],
                    "ordinary training receipt",
                )
            verify(len(z["clock"]) == 2190 and meta["origin"]["mode"] == "control", "six-year physical control")
            profile = z["shumdiag"]
            wet = logits(profile)
            reset = np.arange(len(profile)) % 365 == 0
            entering = np.concatenate((roots[None], z["roots"][:-1]), axis=0)
            entering[reset] = roots
            continuous = jax.device_put((roots, wet, profile, reset))
            anchored = jax.device_put((entering, wet, profile))
            if exes is None:
                exes = []
                builds = []
                for u, v in zip(originals, alternatives, strict=True):
                    data = continuous if len(exes) == 0 else anchored
                    reference, rt = compiled(u, *data)
                    packed, pt = compiled(v, *data)
                    exes.append((reference, packed))
                    builds.append(dict(scan=rt, packed=pt))
                record["compile_s"] = dict(continuous=builds[0], anchored=builds[1])
            proof["all_dry_half_hours"] = int((profile == 0).all(axis=2).sum())
            evidence = dict(provenance=proof)
            for name, executables, data in (("continuous", exes[0], continuous), ("anchored", exes[1], anchored)):
                old, new = (jax.device_get(fn(*data)) for fn in executables)
                evidence[name] = physical_comparison(z, entering, old, new)
            record["cases"][site][arm] = evidence
            if site in ("109", "359", "021.0-111.0") and arm == "base":
                performance[site] = (roots, wet, profile, reset)
            record.update(peak_mib=guard_memory(proc), wall_s=perf_counter() - t)
            write(args.output / "run.json", record)
            print(site, arm, "verified", record["peak_mib"], flush=True)
    del exes
    jax.clear_caches()
    record["edge"] = edge_readbacks(proc)
    record["benchmark"] = benchmark(proc, performance)
    verify(
        record["source"] == scripts(("packed_roots", "rooted_boundary", "root_replay", "root_replay_check")),
        "audit source changed",
    )
    record.update(peak_mib=guard_memory(proc), wall_s=perf_counter() - t)
    write(args.output / "run.json", record)


if __name__ == "__main__":
    import argparse
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "compact", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--cpu", type=int, default=22)
    run(parser.parse_args())
