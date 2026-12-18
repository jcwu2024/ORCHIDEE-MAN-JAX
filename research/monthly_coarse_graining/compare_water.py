"""Post-fit ablation and paired costs on the one-tile water path, excluding C3 and energy."""

import argparse
import json
from pathlib import Path
from time import perf_counter, process_time

from .delivery_capture import sha, verify
from .fit_water import identity, restore, scripts
from .paired_cost import paired, pin


def skill(f, out):
    import jax
    import numpy as np

    from .memory_swap import weights

    verify(all(np.isfinite(x).all() for x in jax.tree.leaves(out)), "finite soil")
    h = np.r_[f["humrel"][0, 0], out.soil.us.sum(-1).ravel()[:-1]].reshape(f["humrel"].shape)
    gate = (h > 1e-8) != (f["humrel"] > 1e-8)
    errors = (out.soil.roots > 0) != (f["roots"] > 0)
    d = out.soil.mc - f["final_mc"]
    return dict(
        mc_rmse=float(np.sqrt(np.mean(d**2))),
        mc_max=float(np.max(abs(d))),
        gate_steps=int(gate.sum()),
        light_gate_steps=int((gate & (f["swdown"] > 1e-8)).sum()),
        root_days=int(errors[:, -1].any(-1).sum()),
        root_steps=int(errors.any(-1).sum()),
        h_mae=float(np.mean(abs(h - f["humrel"]))),
        h_max=float(np.max(abs(h - f["humrel"]))),
        under_errors=int((out.under != f["under"]).sum()),
        limit_mae=float(np.mean(abs(out.limit - f["limit_out"]))),
        limit_max=float(np.max(abs(out.limit - f["limit_out"]))),
        limit_flips=int(((out.limit > 0) != (f["limit_out"] > 0)).sum()),
        balance=float(abs(out.balance).max()),
        min_mc=float(out.soil.mc.min()),
        storage=float(d[-1, -1] @ weights(f["dz"][0, 0])),
        drain_gap=float((out.drain - f["drain"]).sum()),
        runoff_gap=float((out.runoff - f["runoff"]).sum()),
    )


def run(args):
    start = perf_counter()
    proc = pin(args.cpu)
    import jax
    import numpy as np

    from .decoder_learning import join, load_site, scales
    from .retained_water import build
    from .water_decoder import weather_code

    verify(jax.default_backend() == "cpu" and jax.config.x64_enabled and proc.cpu_affinity() == [args.cpu], "CPU x64")
    args.output.mkdir(exist_ok=False, parents=True)
    files = (args.fit / "run.json").read_bytes()
    fit = json.loads(files)
    verify(scripts(list(fit["scripts"])) == fit["scripts"], "source")
    data = {s: load_site(args.source, s) for s in ("109", "359")}
    verify(fit["inputs"] == {s: d[3] for s, d in data.items()}, "inputs")
    norm = scales(list(data.values())).network
    dz, zz = (data["109"][1][key][0, 0] for key in ("dz", "zz"))
    for key, arr in zip(("dz", "zz"), (dz, zz), strict=True):
        np.testing.assert_array_equal(arr, data["359"][1][key][0, 0])
    all_days = join([s for s, *_ in data.values()])
    penm = np.concatenate([f["evapot_penm"] for _, f, *_ in data.values()])
    ix = np.r_[0:7, 94:101, 101:103]

    def take(tree, idx):
        return jax.tree.map(lambda x: x[idx], tree)

    report = dict(
        **identity(args),
        fit=sha(files),
        scripts=scripts(["retained_water", "compare_water"]),
        batch=dict(site109=[1, 2, 3, 4, 5, 6, 7, 95, 96, 97, 98, 99, 100, 101], site359=[1, 2]),
        results={},
        timings={},
    )
    verify(fit["physics"] == report["physics"], "physics")
    encode = jax.jit(weather_code)
    calls = {"forward": {}, "reverse": {}}

    def register(name, fn, operands):
        clock = perf_counter()
        exe = jax.jit(fn).lower(*operands).compile()
        result = jax.device_get(exe(*operands))
        verify(all(np.isfinite(a).all() for a in jax.tree.leaves(result)), name)
        elapsed = perf_counter() - clock
        print(name, "compiled", round(elapsed, 2), flush=True)
        return lambda: exe(*operands), result, elapsed, exe

    def make_core(mode):
        run_day = build(mode, dz, zz)
        many = jax.vmap(run_day, in_axes=(None, None, 0, 0, 0 if mode != "physical" else None, 0))

        def forward(p, sc, dawn, day, code, pen):
            return many(p, sc, dawn, day, code, pen)[1]

        def reverse(p, sc, dawn, day, code, pen, cot):
            def field(initial, net, demand):
                out = forward(p, sc, initial, day._replace(net=net, demand=demand), code, pen)
                return out.soil, out.limit, out.runoff, out.drain, out.growth

            values, back = jax.vjp(field, dawn, day.net, day.demand)
            return values, back(cot)

        return forward, reverse

    cases = [
        ("physical", "physical"),
        ("direct", "learned"),
        ("feedback", "learned"),
        ("feedback", "alpha_b"),
        ("feedback", "b_only"),
    ]
    for arm, mode in cases:
        name = arm if mode in ("physical", "learned") else mode
        forward, reverse = make_core(mode)
        seeds = [None] if mode == "physical" else fit["seeds"]
        entry = report["results"][name] = dict(continuous={})
        for seed in seeds:
            p, code = None, None
            if seed is not None:
                key = f"{arm}_{seed}"
                checkpoint = fit["trials"][key]["phases"][-1]["checkpoint"]
                p, sc = restore(args.fit / (key + "_7.npz"), checkpoint, seed, arm == "feedback", norm)
                jax.tree.map(np.testing.assert_array_equal, norm, sc)
                code = np.asarray(encode(p, sc, all_days.days.weather))

            if seed == seeds[0]:
                operands = jax.device_put(
                    (
                        p,
                        norm,
                        take(all_days.dawn, ix),
                        take(all_days.days, ix),
                        None if code is None else code[ix],
                        penm[ix],
                    )
                )
                go, control, t, compiled = register(name, forward, operands)
                calls["forward"][name] = go
                entry["compile_forward_s"] = t
                values = control.soil, control.limit, control.runoff, control.drain, control.growth
                if mode == "physical":
                    np.testing.assert_allclose(control.soil.mc, all_days.target.mc[ix], rtol=0, atol=1e-8)
                    np.testing.assert_allclose(control.limit, all_days.target.limit[ix], rtol=0, atol=1e-8)
                    rng = np.random.default_rng(18)
                    cot = jax.tree.map(lambda a: rng.normal(size=a.shape), values)
                if not args.forward_only:
                    rev, (returned, grad), t, _ = register(name + " reverse", reverse, (*operands, jax.device_put(cot)))
                    calls["reverse"][name] = rev
                    jax.tree.map(lambda x, y: np.testing.assert_allclose(x, y, rtol=1e-8, atol=1e-8), returned, values)
                    entry.update(
                        compile_reverse_s=t, grad_norm=[float(np.linalg.norm(x)) for x in jax.tree.leaves(grad)]
                    )
            # Keep the timing batch shape, but use identical replicas of each day's
            # problem. Only the first lane is read. Carry every site's own state.
            records = entry["continuous"][str(seed)] = {}
            for site, (sample, f, _, _) in data.items():
                lo = 0 if site == "109" else 101
                state = take(sample.dawn, np.zeros(16, dtype=int))
                history = []
                for i in range(len(f["istp"])):
                    idx = np.full(16, i + lo)
                    out = compiled(
                        p, norm, state, take(all_days.days, idx), None if code is None else code[idx], penm[idx]
                    )
                    current = jax.device_get(out)
                    history.append(take(current, 0))
                    state = state._replace(soil=take(current.soil, (slice(None), -1)), limit=current.limit[:, -1])
                record = skill(f, jax.tree.map(lambda *xs: np.stack(xs), *history))
                records[site] = record
                if mode == "physical":
                    verify(max(record[k] for k in ("mc_max", "h_max", "limit_max", "balance")) < 1e-8, record)
                    verify(
                        not any(record[k] for k in ("root_steps", "gate_steps", "under_errors", "limit_flips")), record
                    )
                print(name, seed, site, record, flush=True)
        (args.output / "progress.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf8")

    # Weather is fixed across inverse trials. Report uncached encoding cost separately.
    p, norm, _, day, *_ = operands

    def code_task():
        return encode(p, norm, day.weather)

    jax.block_until_ready(code_task())
    calls["forward"]["weather_only"] = code_task
    for kind, collection in calls.items():
        if collection:
            for call in collection.values():
                jax.block_until_ready(call())
            report["timings"][kind] = paired(collection, 11, 5)
    report.update(wall_s=perf_counter() - start, cpu_s=process_time(), peak_mib=proc.memory_info().peak_wset / 2**20)
    (args.output / "run.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("source", "fit", "output"):
        parser.add_argument("--" + flag, type=Path, required=True)
    parser.add_argument("--cpu", type=int, default=4)
    parser.add_argument("--forward-only", action="store_true")
    run(parser.parse_args())
