"""Recover physical half-hour stages and replay 13 outputs under prescribed exchanges.

Control labels are tied to their own trajectory. They are never network predictions.
The state carried through the day boundary is the ledger's own mc, nroot and us.
"""

import argparse
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

from .delivery_capture import sha, verify
from .memory_swap import weights
from .paired_cost import paired, pin


def peak(x):
    import numpy as np

    return float(np.max(np.abs(x)))


def load(path, site):
    import numpy as np

    from jax_orchidee.driver.stomate_boundary import paper_case_cwrr_vertical_soil_grid_from_used_run_def

    info = json.loads((path / "run.json").read_bytes())
    verify(info["matched_fields"] == 42 and not info["readout_differences"], "exact exchange readout required")
    deck = path / "used_run.def"
    verify(sha(deck.read_bytes()) == info["deck_sha256"], "run.def")
    grid = paper_case_cwrr_vertical_soil_grid_from_used_run_def(deck)
    for filename, key in (("stages.npz", "frames"), ("days.jsonl", "daily")):
        verify(sha((path / filename).read_bytes()) == info[key], key)
    verify(info["physics"] == "6219279e75803ed1d36847771e56e18689a55001", "delivery tree")
    with np.load(path / "stages.npz", allow_pickle=False) as z:
        f = dict(z)
    np.testing.assert_array_equal(f["dz"][0, 0], np.asarray(grid.dnh) * 1000)
    np.testing.assert_array_equal(f["zz"][0, 0], np.asarray(grid.znh) * 1000)
    days = info["days"]
    expected = {"109": ("109.0-103.0", 2002, 101, 718320), "359": ("359.0-071.0", 1963, 7, 35040)}
    verify((info["site"], info["year"], days, info["initial_clock"]) == expected[site], "window")
    for k, v in f.items():
        verify(v.shape[:2] == (days, 48) and np.isfinite(v).all(), k)
    np.testing.assert_array_equal(f["istp"].ravel(), info["initial_clock"] + np.arange(1, 48 * days + 1))
    verify(info["days"] == len((path / "days.jsonl").read_bytes().splitlines()), "daily rows")
    return f, info


def validate(f):
    """Check the active branch, source clock transfers and independent control volumes."""
    import numpy as np

    from jax_orchidee.sechiba import hydrol as hy

    dz = f["dz"][0, 0]
    w = weights(dz)
    # The source fixes the final node at 2 m, but keeps the spacing
    # sequence generated from the finite-precision DEPTH_TOPTHICK.
    np.testing.assert_equal(f["zz"][0, 0, -1], 2000.0)
    for k in ("dz", "zz"):
        np.testing.assert_array_equal(f[k], np.broadcast_to(f[k][0, 0], f[k].shape))
    for k in ("areas", "mask"):
        expected = np.zeros_like(f[k])
        expected[..., 3] = 1.0
        np.testing.assert_array_equal(f[k], expected, err_msg=k)
    for k in (
        "frozen",
        "peat_hydro",
        "doponds",
        "reinf_slope",
        "reinfiltration",
        "irrigation",
        "subsink",
        "inlet_store",
        "final_store",
        "precip_snow",
    ):
        np.testing.assert_array_equal(f[k], 0, err_msg=k)
    for k, value in (
        ("njsc", 2),
        ("free_drain", 1),
        ("vegtot", 1),
        ("veget_max", 1),
        ("mcs", hy.USDA_MCS[1]),
        ("mcr", hy.USDA_MCR[1]),
        ("dt_days", 1 / 48),
    ):
        np.testing.assert_allclose(f[k], value, atol=1e-14, rtol=0, err_msg=k)
    for before, after in (
        ("inlet_mc", "final_mc"),
        ("inlet_roots", "roots"),
        ("inlet_us", "uptake"),
        ("limit", "limit_out"),
        ("humrel", "end_humrel"),
    ):
        a, b = (f[key].reshape(-1, *f[key].shape[2:]) for key in (before, after))
        np.testing.assert_allclose(a[1:], b[:-1], rtol=0, atol=1e-12, err_msg=before)

    net = f["ground"] + f["inlet_store"] - f["bare"]
    uptake = f["sink"].sum(-1)
    gaps = dict(
        liquid_start=peak(f["inlet_mc"] - f["inlet_mcl"]),
        liquid_end=peak(f["final_mc"] - f["liquid"]),
        inlet_supply=peak(f["inlet_us"].sum(-1) - f["humrel"]),
        top=peak(np.maximum(-net, 0) - f["flux_top"]),
        rain=peak(np.maximum(net, 0) - f["flux_infilt"]),
        infiltration=peak((f["infilt_mc"] - f["inlet_mc"]) @ w - f["accepted"]),
        runoff=peak(f["accepted"] + f["rejected"] - f["flux_infilt"]),
        drainage=peak(f["raw_drain"] + f["correction"] - f["corrected_drain"]),
        excess=peak((f["raw_mc"] - f["over_mc"]) @ w - f["over_drain"] - f["over_runoff"]),
        redistribution=peak((f["final_mc"] - f["over_mc"]) @ w),
        total=peak(f["final_mc"] @ w - f["tmcint"]),
        demand=peak(uptake - np.where(f["humrel"] > 1e-8, f["transpir"], 0.0)),
        storage=peak((f["final_mc"] - f["inlet_mc"]) @ w - net + uptake + f["runoff"] + f["drain"]),
    )
    print("source gaps", gaps, flush=True)
    verify(max(gaps.values()) < 1e-8, gaps)
    return net, gaps


def labels(dz, net, f):
    import jax

    from .water_ledger import encode

    axes = (None,) + (0,) * 8
    label = jax.jit(jax.vmap(jax.vmap(encode, in_axes=axes), in_axes=axes))
    budget = f["tmcint"] - f["tmc_dummy"] - f["flux_bottom"]
    return jax.device_get(
        label(
            dz, f["inlet_mc"], net, f["sink"], f["infilt_mc"], f["raw_mc"], f["corrected_drain"], budget, f["potential"]
        )
    )


def coverage(f, label, selection):
    import numpy as np

    alpha, b = label.proposal[..., 0], label.proposal[..., 12]
    alpha_valid = label.alpha_mask & selection[:, None]
    b_valid = label.b_mask & selection[:, None]

    def span(v):
        return [float(v.min()), float(v.max())] if v.size else []

    return dict(
        days=int(selection.sum()),
        # Pre-adjustment wind belongs to forcing. The canopy speed also
        # depends on previous z0m (driver/orchestration.py 7241-7254).
        raw_speed=span(np.hypot(f["u"][selection], f["v"][selection])),
        adjusted_speed=span(f["wspeed"][selection]),
        wet_steps=int((f["flux_infilt"][selection] > 0).sum()),
        active_alpha=int(alpha_valid.sum()),
        alpha_range=span(alpha[alpha_valid]),
        active_b=int(b_valid.sum()),
        negative_b=int((b[b_valid] < 0).sum()),
        b_range=span(b[b_valid]),
        active_beta=int((f["limit_out"][selection] > 0).sum()),
        under_steps=int(f["under"][selection].sum()),
        infiltration_layers=int(((f["infilt_mc"][selection] - f["inlet_mc"][selection]) > 1e-12).sum(-1).max()),
        overflow_steps=int((f["over_drain"][selection] > 1e-12).sum()),
        runoff_mm=float(f["runoff"][selection].sum()),
        drain_mm=float(f["drain"][selection].sum()),
        corrected_budget_max_mm=peak(label.balance[selection]),
        altered_bins=int((f["before_bin_i"][selection] != f["after_bin_i"][selection]).sum()),
        min_drain=float(label.proposal[selection, ..., 11].min()),
        freeze_enabled=bool(f["ok_freeze_cwrr"][selection].any()),
    )


def simulate(dz, initial, net, demand, proposal, potential, bare, area):
    import jax

    from .water_ledger import settle

    def step(state, inputs):
        out = settle(dz, state, *inputs)
        return out.soil, out

    return jax.lax.scan(step, initial, (net, demand, proposal, potential, bare, area))


def replay(f, net, label, reset, day):
    """Only the initial state is read from reference when reset is false."""
    import jax
    import numpy as np

    from .causal_water import Soil

    days = len(net)
    dz = f["dz"][0, 0]
    inputs = (net, f["transpir"], label.proposal, f["potential"], f["frac_bare"], f["vegtot"])
    outputs, entries = [], []
    for i in range(days):
        if i == 0 or reset:
            state = Soil(*(f[k][i, 0] for k in ("inlet_mc", "inlet_roots", "inlet_us")))
        entries.append(np.asarray(state.us).sum())
        state, out = day(dz, state, *(v[i] for v in inputs))
        outputs.append(out)
    merged = jax.tree.map(lambda *xs: np.stack(xs), *outputs)
    return merged, np.column_stack((entries, merged.soil.us[:, :-1].sum(-1)))


def compare(f, out, h, gpp, selection):
    import numpy as np

    d = selection
    gaps = {
        key: peak(v[d] - f[key][d])
        for key, v in (
            ("infilt_mc", out.after_infilt),
            ("raw_mc", out.before_corrections),
            ("final_mc", out.soil.mc),
            ("uptake", out.soil.us),
            ("roots", out.soil.roots),
            ("sink", out.sink),
            ("humrel", h),
            ("vegstress", out.growth),
            ("limit_out", out.limit),
            ("corrected_drain", out.drain_used),
            ("drain", out.drain),
            ("runoff", out.runoff),
            ("gpp", gpp),
        )
    }
    gaps.update(
        water_end_mm=peak((out.soil.mc[d, -1] - f["final_mc"][d, -1]) @ weights(f["dz"][0, 0])),
        balance_mm=peak(out.balance[d]),
        daily_balance_mm=peak(out.balance[d].sum(1)),
        daily_gpp=peak((gpp[d] - f["gpp"][d]).sum(1)),
    )
    counts = dict(
        infeasible=int((~out.feasible[d]).sum()),
        supply=int(((h[d] > 1e-8) != (f["humrel"][d] > 1e-8)).sum()),
        root_support=int(np.any((out.soil.roots[d] > 0) != (f["roots"][d] > 0), axis=-1).sum()),
        low_water=int((out.under[d] != f["under"][d]).sum()),
        bare_gate=int(((out.limit[d] > 0) != (f["limit_out"][d] > 0)).sum()),
    )
    # Separate normalized weights near wilting from the realized uptake,
    # node support, active switches and mass/flux tolerances.
    verify(not any(counts.values()), counts)
    verify(all(v < 1e-8 for k, v in gaps.items() if k != "roots"), gaps)
    root_gap = np.abs(out.soil.roots[d] - f["roots"][d])
    loc = np.unravel_index(root_gap.argmax(), root_gap.shape)
    peak_location = dict(
        day=int(np.flatnonzero(d)[loc[0]] + 1),
        step=int(loc[1] + 1),
        node=int(loc[2] + 1),
        end_supply=float(f["end_humrel"][d][loc[:2]]),
    )
    return dict(max_abs=gaps, errors=counts, peak_root_weight=peak_location)


def benchmark(f, net, label):
    """Time a 16-day diagnostic batch, differentiating the 13 proposed quantities only."""
    import jax
    import numpy as np

    from .causal_water import Soil

    # The primary January window never activates the second infiltration
    # stage. Include the rewetting to test gradients of all thirteen channels.
    ix = np.r_[0:9, 94:101]
    state = Soil(*(f[k][ix, 0] for k in ("inlet_mc", "inlet_roots", "inlet_us")))
    dz = f["dz"][0, 0]
    batch = jax.vmap(simulate, in_axes=(None, 0, 0, 0, 0, 0, 0, 0))

    def forward(proposals, entry, water, demand, pot, bare, area):
        _, out = batch(dz, entry, water, demand, proposals, pot, bare, area)
        return out.soil.mc, out.soil.us, out.growth, out.limit, out.runoff, out.drain

    def reverse(q, *data):
        *conditions, cot = data
        y, pull = jax.vjp(lambda p: forward(p, *conditions), q)
        return y, pull(cot)[0]

    q, *args = jax.device_put(
        (
            label.proposal[ix],
            state,
            net[ix],
            f["transpir"][ix],
            f["potential"][ix],
            f["frac_bare"][ix],
            f["vegtot"][ix],
        )
    )
    rng = np.random.default_rng(20261218)
    tick = time.perf_counter()
    run = jax.jit(forward).lower(q, *args).compile()
    target = jax.device_get(run(q, *args))
    compile_forward = time.perf_counter() - tick
    np.testing.assert_allclose(target[0], f["final_mc"][ix], atol=1e-8, rtol=0)
    cot = jax.device_put(tuple(rng.normal(size=a.shape) for a in target))
    tick = time.perf_counter()
    adjoint = jax.jit(reverse).lower(q, *args, cot).compile()
    values, gradient = jax.device_get(adjoint(q, *args, cot))
    compile_reverse = time.perf_counter() - tick
    for a, b in zip(values, target, strict=True):
        np.testing.assert_allclose(a, b, rtol=0, atol=1e-10)
    verify(np.isfinite(gradient).all(), "proposal gradients")
    direction = rng.normal(size=q.shape)
    tangent = jax.device_get(
        jax.jit(lambda p, d, *x: jax.jvp(lambda z: forward(z, *x), (p,), (d,))[1])(q, direction, *args)
    )
    left = sum(float(np.vdot(a, b)) for a, b in zip(cot, tangent, strict=True))
    right = float(np.vdot(gradient, direction))
    np.testing.assert_allclose(left, right, rtol=1e-8, atol=1e-8)
    norms = np.linalg.norm(gradient.reshape(-1, 13), axis=0)
    verify((norms > 0).all(), norms)
    stats = paired(dict(forward=lambda: run(q, *args), reverse=lambda: adjoint(q, *args, cot)), 9, 5)
    return dict(
        timings=stats,
        days=(ix + 1).tolist(),
        adjoint=[left, right],
        compile_and_first_s=[compile_forward, compile_reverse],
        gradient_norms=norms.tolist(),
    )


def run(args):
    start = time.perf_counter()
    proc = pin(args.cpu)
    import jax
    import numpy as np

    import jax_orchidee

    from .canopy_cost import capture, prepare
    from .delivery_feedback import canopy
    from .interface_resolution import calculate, environment
    from .ledger_events import events

    verify(jax.default_backend() == "cpu" and jax.config.x64_enabled and proc.cpu_affinity() == [args.cpu], "CPU x64")
    frames, _, _, _, template_hash = capture(args.root)
    template = prepare(frames)
    c3 = jax.jit(jax.vmap(canopy, in_axes=(0, None)))
    report = dict(
        command=sys.argv,
        head=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        module=jax_orchidee.__file__,
        python=sys.executable,
        platform=platform.platform(),
        template=template_hash,
        cpu=args.cpu,
        jax=jax.__version__,
        numpy=np.__version__,
        scripts={
            name: sha(Path(__file__).with_name(name).read_bytes())
            for name in ("stage_replay.py", "water_ledger.py", "ledger_events.py")
        },
        sites={},
    )
    day = jax.jit(simulate)
    args.output.mkdir(exist_ok=False, parents=True)
    for site in args.sites:
        path = args.source / (site + "-boundary")
        f, meta = load(path, site)
        net, check = validate(f)
        dz = f["dz"][0, 0]
        label = labels(dz, net, f)
        verify(label.proposal.shape == (*net.shape, 13) and np.isfinite(label.proposal).all(), "labels")
        archive = args.output / (site + ".npz")
        np.savez_compressed(archive, istp=f["istp"], **label._asdict())
        days = np.arange(1, len(net) + 1)
        primary = (days <= 16) | (days >= 99)
        groups = {"primary": primary, "all": days > 0}
        if site == "109":
            groups.update(rewet=(days >= 95), january=days == 7, april=days == 100)
        result = report["sites"][site] = dict(
            capture=sha((path / "run.json").read_bytes()),
            frames=meta["frames"],
            labels=sha(archive.read_bytes()),
            source=check,
            coverage={k: coverage(f, label, d) for k, d in groups.items()},
        )
        print("coverage", site, result["coverage"]["all"], flush=True)
        env = environment(f)
        exact = calculate(c3, env, template)
        np.testing.assert_allclose(exact, f["gpp"], atol=1e-10, rtol=0)
        result["c3_control"] = peak(exact - f["gpp"])
        for name, reset in (("daily", True), ("continuous", False)):
            out, h = replay(f, net, label, reset, day)
            gpp = calculate(c3, dict(env, humrel=h), template)
            result[name] = {k: compare(f, out, h, gpp, d) for k, d in groups.items()}
            print(name, site, result[name]["all"], flush=True)
        if site == "109":
            report["events"] = events(f)
            for row in report["events"]["paths"]:
                if row["path"] == "matched" or row["pct"] == 100:
                    verify(
                        row["finite"]
                        and not row["infeasible_steps"]
                        and not row["all_gate_steps"]
                        and not row["end_root_mismatch_nodes"]
                        and not row["under_mismatch"]
                        and max(row["peak_mc_error"], row["peak_humrel_error"], row["balance_max_mm"]) < 1e-8,
                        row,
                    )
            report["benchmark"] = benchmark(f, net, label)
    report.update(
        cpu_s=time.process_time(), wall_s=time.perf_counter() - start, peak_mib=proc.memory_info().peak_wset / 2**20
    )
    (args.output / "run.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("root", "source", "output"):
        parser.add_argument("--" + flag, type=Path, required=True)
    parser.add_argument("--sites", nargs="+", choices=("109", "359"), default=["359", "109"])
    parser.add_argument("--cpu", type=int, default=4)
    run(parser.parse_args())
