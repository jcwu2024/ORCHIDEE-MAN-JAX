"""One archived 359 site-year, live carbon, controlled water, no teacher GPP."""

import argparse
import json
from pathlib import Path
from time import perf_counter

from .canopy_cost import capture, prepare
from .paired_cost import paired, pin
from .water_interface import expanded, photo, read


def trajectory(state, met, env, params, template):
    import jax
    import jax.numpy as jnp

    from .carbon_pilot import biomass
    from .feedback import canopy, feedback_day

    def advance(s, x):
        weather, air_root_limit = x
        pair = canopy(s, params[0])
        gpp = photo(pair, weather, template)
        new, b = feedback_day(s, jnp.concatenate((gpp[None], air_root_limit)), params[1:])
        balance = (new[:12] - s[:12]).sum() + b.dead.sum() + b.turnover.sum() - b.npp
        return new, jnp.concatenate((jnp.array([gpp, b.npp]), biomass(new), jnp.array([pair[0], balance])))

    return jax.lax.scan(advance, state, (env, met))[1]


def response(state, met, env, params, template, direction):
    import jax

    return jax.jvp(lambda p: trajectory(state, met, env, p, template), (params,), (direction,))


def run(args):
    proc = pin(args.cpu)
    import jax
    import numpy as np

    from .audit_v6 import CPU, SITES, digest, require, write_csv
    from .feedback import load_pair
    from .response_audit import NAMES, monthly

    require(jax.default_backend() == "cpu" and jax.config.x64_enabled and proc.cpu_affinity() == [args.cpu], "runtime")
    frames, _, _, levels, sha = capture(args.root)
    template = prepare(frames)
    env, _, water, _, gpp, source = read(args.root, args.archive, 2, 1963, frames)
    _, w, v = load_pair(args.root, args.archive, "ordinary")
    np.testing.assert_array_equal(gpp, w.forcing[:, 0])
    folder = args.root / "outputs/reviews/main-physics-20261213/pft14-gradient-cpu-handoff/annual/ad"
    design = json.loads((folder / "design.json").read_bytes())
    require(
        design["production_commit"] == CPU and design["site"] == SITES[2] and design["year"] == 1963, "CPU reference"
    )
    names = ("vcmax25", "alloc_min", "residence_time", "maint_resp_slope_c")
    base = np.r_[v, w.params]
    np.testing.assert_array_equal(base, [design["parameters"][k]["value"] for k in names])
    batch = 16
    cases = ("daily", "start", "linear", "monthly", "unlimited")
    # First four lanes are the same primal with four independent JVPs.
    # Lanes 6-9 vary water. The remaining pairs test the VCMAX25 step size.
    labels = ["daily"] * 6 + list(cases[1:]) + ["daily"] * 6
    p = np.tile(base, (batch, 1))
    changes = {4: 1e-5, 10: 1e-4, 12: 1e-6, 14: 1e-7}
    for lane, size in changes.items():
        p[lane : lane + 2, 0] += [v * size, -v * size]
    directions = np.eye(4)[[0, 1, 2, 3] + [0] * 12]
    stack = [expanded(env, water[k]) for k in labels]
    weather = {k: np.stack([entry[k] for entry in stack]) for k in stack[0]}
    inputs = jax.block_until_ready(
        jax.device_put(
            (np.tile(w.states[0], (batch, 1)), np.tile(w.forcing[:, 1:], (batch, 1, 1)), weather, p, template)
        )
    )
    calls, meta, answers = {}, {}, {}
    for name, fn, axes, data in (
        ("forward", trajectory, (0, 0, 0, 0, None), inputs),
        ("jvp", response, (0, 0, 0, 0, None, 0), (*inputs, jax.device_put(directions))),
    ):
        t = perf_counter()
        exe = jax.jit(jax.vmap(fn, in_axes=axes)).lower(*data).compile()
        meta[name] = dict(compile_s=perf_counter() - t, temp_bytes=exe.memory_analysis().temp_size_in_bytes)
        calls[name] = lambda exe=exe, data=data: exe(*data)
        t = perf_counter()
        answers[name] = jax.device_get(calls[name]())
        meta[name]["first_s"] = perf_counter() - t
        print(name, meta[name], flush=True)
    y = answers["forward"]
    primal, dy = answers["jvp"]
    require(np.isfinite(y).all() and np.isfinite(dy).all(), "finite")
    np.testing.assert_allclose(primal, y, rtol=0, atol=1e-9)
    np.testing.assert_allclose(y[:, :, 5], 0.0, rtol=0, atol=1e-9)
    np.testing.assert_allclose(y[0, 1, 0], gpp[1], rtol=0, atol=1e-9)
    checks = []
    for lane, size in changes.items():
        diff = (y[lane, :, :4] - y[lane + 1, :, :4]) / (2 * v * size)
        err = diff - dy[0, :, :4]
        gates = np.searchsorted(levels, y[lane : lane + 2, :, 4], side="right")
        for i, name in enumerate(NAMES[:4]):
            checks.append(
                dict(
                    relative_step=size,
                    field=name,
                    gate_disagreement=int(np.count_nonzero(gates[0] != gates[1])),
                    worst_day=int(abs(err[:, i]).argmax() + 1),
                    max_daily_abs=abs(err[:, i]).max(),
                    annual_abs=abs(err[:, i].mean()),
                    annual_relative_pct=100 * abs(err[:, i].mean() / dy[0, :, i].mean()),
                )
            )
        if lane == 4:
            fd = diff
    rows, months, refs = [], [], {}
    for j, k in enumerate(names):
        raw = (folder / "run" / (k + "-progress.json")).read_bytes()
        refs[k] = digest(raw)
        prog = json.loads(raw)
        target = np.array(prog["daily_primal"])[:, :4]
        tangent = np.array(prog["daily_jvp"])[:, :4]
        np.testing.assert_allclose(
            target,
            np.column_stack((gpp, w.reference["npp"], w.reference["agb"], w.reference["bgb"])),
            atol=2e-9,
            rtol=0,
        )
        for lane in [0, 6, 7, 8, 9] if j == 0 else [j]:
            m, dm = monthly(y[lane, :, :4]), monthly(dy[lane, :, :4])
            mt, dt = monthly(target), monthly(tangent)
            for i, field in enumerate(NAMES[:4]):
                rows.append(
                    dict(
                        water=labels[lane],
                        param=k,
                        field=field,
                        annual=y[lane, :, i].mean(),
                        cpu=target[:, i].mean(),
                        derivative=dy[lane, :, i].mean(),
                        cpu_derivative=tangent[:, i].mean(),
                        fd=fd[:, i].mean() if lane == 0 else None,
                        peak_month_gap=abs(m[:, i] - mt[:, i]).max(),
                        peak_month_grad_gap=abs(dm[:, i] - dt[:, i]).max(),
                    )
                )
                if lane == 0:
                    for month in range(12):
                        months.append(
                            dict(
                                month=month + 1,
                                field=field,
                                value=m[month, i],
                                cpu=mt[month, i],
                                derivative=dm[month, i],
                                cpu_derivative=dt[month, i],
                            )
                        )
    stats = paired(calls, args.repeats)
    meta.update(
        source=source,
        sha256=sha,
        ref=refs,
        window=w.sources,
        cpu=args.cpu,
        jax=jax.__version__,
        numpy=np.__version__,
        batch=batch,
        stats=stats,
        max_balance=float(abs(y[:, :, 5]).max()),
        peak_mib=proc.memory_info().peak_wset / 2**20,
    )
    args.output.mkdir(parents=True, exist_ok=False)
    write_csv(args.output / "annual.csv", rows)
    write_csv(args.output / "differences.csv", checks)
    write_csv(args.output / "months.csv", months)
    (args.output / "run.json").write_text(json.dumps(meta, indent=2), encoding="utf8")
    print("ms per point-year", {k: v["median_ms"] / batch for k, v in stats.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "archive", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--cpu", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=5)
    run(parser.parse_args())
