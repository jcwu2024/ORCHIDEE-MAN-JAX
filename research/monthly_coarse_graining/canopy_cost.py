"""One captured day only. Preserve the PFT14 layer test and time the cost of reuse."""

import argparse
import json
import sys
from pathlib import Path
from time import perf_counter

from .paired_cost import paired, pin


def prepare(frames):
    import jax.numpy as jnp

    from jax_orchidee.sechiba.diffuco import DiffucoLAILightTable

    def stack(name):
        return {k: jnp.asarray([r[name][k] for r in frames]) for k in frames[0][name]}

    return (
        stack("c3_inputs"),
        DiffucoLAILightTable(**stack("lai_light")),
        jnp.asarray([r["veget_cov_max"] for r in frames]),
    )


def at_frame(data, light, area, lai, vc):
    import jax.numpy as jnp

    from jax_orchidee.sechiba.diffuco import diffuco_trans_co2_c3_pft_explicit

    args = dict(data, lai=lai[None], vcmax=vc[None])
    result = diffuco_trans_co2_c3_pft_explicit(**args, lai_light=light)
    # diffuco_trans_co2 2820-2821, 2836-2841, 2897. Fixed PFT14.
    amount = result.canopy.assimi[0] * jnp.diff(light.laitab)
    for key in ("control_salinity", "control_inudate", "veget_max"):
        amount = amount * data[key][0]
    amount = amount * 12e-6 * data["dt_sechiba"] / area
    return result.output.gpp[0, 0] / area, amount


def daily(pair, data):
    import jax

    point, _ = jax.vmap(at_frame, in_axes=(0, 0, 0, None, None))(*data, *pair)
    return point.sum()


def build(pair, data, curved=False):
    """One JVP for all layers with their LAI gates open and all other inputs held."""
    import jax
    import jax.numpy as jnp

    light = data[1].laitab[0]

    def layers(vc):
        _, amount = jax.vmap(at_frame, in_axes=(0, 0, 0, None, None))(*data, light[-1], vc)
        return amount.sum(0)

    def tangent(vc):
        return jax.jvp(layers, (vc,), (jnp.ones_like(vc),))

    if curved:
        (base, deriv), (_, curvature) = jax.jvp(tangent, (pair[1],), (jnp.ones_like(pair[1]),))
        return light[:-1], pair[1], base, deriv, curvature
    base, deriv = tangent(pair[1])
    return light[:-1], pair[1], base, deriv


def second_order(pair, data):
    return build(pair, data, curved=True)


def reuse(pair, table):
    """Exact geometric layer mask, Taylor expansion in effective Vcmax within fixed environment."""
    import jax.numpy as jnp

    starts, v0, base, slope, *curvature = table
    dv = pair[1] - v0
    amounts = base + dv * slope
    if curvature:
        amounts = amounts + 0.5 * dv**2 * curvature[0]
    return jnp.where((pair[0] > 0.01) & (starts <= pair[0]), amounts, 0.0).sum()


def with_derivative(function):
    import jax
    import jax.numpy as jnp

    def response(pair, data):
        return jax.jvp(lambda x: function(x, data), (pair,), (jnp.asarray([0.0, 1.0]),))

    return response


def timed(function, inputs):
    import jax

    t = perf_counter()
    exe = jax.jit(jax.vmap(function)).lower(*inputs).compile()
    compile_s = perf_counter() - t

    def call():
        return exe(*inputs)

    t = perf_counter()
    first = jax.block_until_ready(call())
    meta = dict(
        compile_s=compile_s, first_ms=(perf_counter() - t) * 1000, temp_bytes=exe.memory_analysis().temp_size_in_bytes
    )
    jax.block_until_ready(call())
    return call, meta, first


def capture(root):
    import numpy as np

    from .audit_v6 import SITES, digest, require

    path = root / "outputs/reviews/main-physics-20261211/vcmax25-gradients/capture-02/day2-actual.json"
    raw = path.read_bytes()
    record = json.loads(raw)
    frames = record["steps"]
    require(record["site"] == SITES[2] and record["pft"] == 14 and int(record["year"]) == 1963, "case")
    require([r["istp"] for r in frames] == list(range(35089, 35137)), "clock")
    active = [r for r in frames if r["c3_inputs"]["swdown"][0] > 0.0]
    require(all(r["pft14_area_gpp"] == 0.0 for r in frames if r["c3_inputs"]["swdown"][0] <= 0.0), "dark frame")
    pair = np.array([frames[0]["c3_inputs"][k][0] for k in ("lai", "vcmax")])
    levels = np.array(frames[0]["lai_light"]["laitab"])
    require(len(levels) == 21 and np.all(np.diff(levels) > 0), "20 C3 layers")
    for r in frames:
        require(not r["c3_inputs"]["ok_laidev"] and r["c3_inputs"]["arjv"] == 2.45495497223, "PFT14 experiment")
        np.testing.assert_array_equal(r["lai_light"]["laitab"], levels)
        np.testing.assert_array_equal([r["c3_inputs"][k][0] for k in ("lai", "vcmax")], pair)
    return frames, active, pair, levels, digest(raw)


def run(args):
    proc = pin(args.cpu)
    import jax
    import numpy as np

    from .audit_v6 import require, write_csv

    require(jax.default_backend() == "cpu" and jax.config.x64_enabled and proc.cpu_affinity() == [args.cpu], "backend")
    frames, active, pair, levels, sha256 = capture(args.root)

    def batch(data):
        return jax.block_until_ready(
            jax.device_put(jax.tree.map(lambda x: np.repeat(np.asarray(x)[None], args.batch, axis=0), data))
        )

    source = batch(prepare(frames))
    sun = batch(prepare(active))
    pairs = batch(pair)
    funcs = {}
    meta = {}
    # Environmental arrays are executable arguments. No data-specific constant folding.
    make, meta["build"], table = timed(build, (pairs, sun))
    curve, meta["build2"], table2 = timed(second_order, (pairs, sun))
    calls = {}
    for name, data, fun in [
        ("full", source, daily),
        ("sun", sun, daily),
        ("reuse", table, reuse),
        ("quadratic", table2, reuse),
    ]:
        calls[name], meta[name], _ = timed(fun, (pairs, data))
        derivative = with_derivative(fun)
        apply, meta[name + "_jvp"], result = timed(derivative, (pairs, data))
        calls[name + "_jvp"] = apply
        funcs[name] = jax.jit(jax.vmap(derivative))
        np.testing.assert_allclose(result[0], sum(r["pft14_area_gpp"] for r in frames), atol=1e-11, rtol=0)
        print(name, result[0][0], result[1][0], flush=True)
    calls["build"] = make
    calls["build2"] = curve
    stats = paired(calls, args.repeats, args.inner)
    # Use fresh executable arguments for every test, including the table's exact gates.
    index = np.searchsorted(levels, pair[0], side="right")
    lower, upper = levels[index - 1 : index + 1]
    test_lai = (lower - 1e-7, lower, lower + 1e-7, pair[0], upper - 1e-7, upper, upper + 1e-7)
    scenarios = [(lai, d) for lai in test_lai for d in (-0.2, -0.1, -0.05, -0.01, 0.0, 0.01, 0.05, 0.1, 0.2)]
    rows = []
    for i in range(0, len(scenarios), args.batch):
        group = scenarios[i : i + args.batch]
        values = np.array([[lai, pair[1] * (1 + d)] for lai, d in group] + [pair.tolist()] * (args.batch - len(group)))
        results = [
            np.asarray(funcs[key](values, data))
            for key, data in [("full", source), ("sun", sun), ("reuse", table), ("quadratic", table2)]
        ]
        exact, daylight, approx, quad = results
        require(np.isfinite(results).all(), "finite values")
        np.testing.assert_allclose(daylight, exact, atol=1e-11, rtol=0)
        for j, (lai, d) in enumerate(group):
            if d == 0:
                np.testing.assert_allclose(exact[:, j], approx[:, j], atol=1e-11, rtol=0)
                np.testing.assert_allclose(exact[:, j], quad[:, j], atol=1e-11, rtol=0)
            rows.append(
                dict(
                    lai=lai,
                    vc_change=d,
                    vcmax=values[j, 1],
                    gpp=exact[0, j],
                    slope=exact[1, j],
                    daylight_error=daylight[0, j] - exact[0, j],
                    slope_error=daylight[1, j] - exact[1, j],
                    estimated=approx[0, j],
                    estimated_slope=approx[1, j],
                    quadratic=quad[0, j],
                    quadratic_slope=quad[1, j],
                )
            )
    args.output.mkdir(parents=True, exist_ok=False)
    write_csv(args.output / "response.csv", rows)
    info = dict(
        sha256=sha256,
        cpu=args.cpu,
        python=sys.executable,
        jax=jax.__version__,
        numpy=np.__version__,
        batch=args.batch,
        inner=args.inner,
        repeats=args.repeats,
        sun=len(active),
        all_frames=len(frames),
        meta=meta,
        timings=stats,
        peak_mib=proc.memory_info().peak_wset / 2**20,
    )
    (args.output / "cost.json").write_text(json.dumps(info, indent=2), encoding="utf8")
    print({k: round(r["median_ms"], 4) for k, r in stats.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("root", "output"):
        parser.add_argument("--" + option, type=Path, required=True)
    parser.add_argument("--cpu", type=int, default=2)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--repeats", type=int, default=12)
    parser.add_argument("--inner", type=int, default=8)
    run(parser.parse_args())
