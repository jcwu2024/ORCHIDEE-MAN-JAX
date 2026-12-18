"""Isolate frequency of physical flow refresh under the same controlled errors.

Both paths use the physical column and prescribed exchanges. No student is
trained or timed here. The daily reference even knows that day's actual
exchanges, so neither method represents achievable network accuracy.
"""

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

from .delivery_capture import sha, verify
from .paired_cost import pin
from .stage_replay import load, peak, validate


def disturbances(days, seed):
    """Paired errors on the ten signed redistribution flows, never on external water."""
    import numpy as np

    signs = np.random.default_rng(seed).choice([-1.0, 1.0], size=(days, 48, 10))
    series = {"zero": np.zeros_like(signs)}
    for name, pattern in (("bias", np.ones_like(signs)), ("random", signs)):
        for factor in (0.001, -0.001, 0.01, -0.01):
            series[f"{name}{factor:+g}"] = factor * pattern
    # Follow-up isolation of the first observed root mismatch on January 6.
    # Resume unperturbed physics after the pulse, without resetting the state.
    if days >= 6:
        for label, window in (("only6", slice(5, 6)), ("first6", slice(6)), ("after6", slice(6, None))):
            pulse = np.zeros_like(signs)
            pulse[window] = 1.0
            for factor in (0.01, -0.01):
                series[f"{label}{factor:+g}"] = factor * pulse
        for sign in ("+", "-"):
            pulse = series[f"only6{sign}0.01"]
            first = np.zeros_like(pulse)
            first[..., 0] = pulse[..., 0]
            series[f"face1_day6{sign}0.01"] = first
            series[f"others_day6{sign}0.01"] = pulse - first
    return list(series), np.stack(list(series.values()), axis=1)


def make_day(dz, zz, online, *, same_amount=False):
    import jax
    import jax.numpy as jnp

    from .causal_water import column
    from .ledger_events import teacher_step
    from .water_ledger import settle

    advance = teacher_step(column(dz, zz, with_tile=True), dz)

    def day(start, inputs, errors):
        water = inputs[:4]
        # The daily path also responds to its OWN dawn state, never to a
        # recorded dawn. Only its within-day proposals are fixed ahead of time.
        planned = None if online else jax.lax.scan(advance, start, water)[1].proposal

        def step(state, row):
            x, plan, error = row
            net, demand, _, potential, bare, area = x
            q = advance(state, x[:4])[1].proposal if online else plan
            # The secondary attribution control applies the same signed
            # amount (1% of F1) to each tested face, even if its own flow is small.
            perturbation = (q[1] if same_amount else q[1:11]) * error
            proposed = q.at[1:11].add(perturbation)
            out = settle(dz, state, net, demand, proposed, potential, bare, area)
            return out.soil, (
                state.us.sum(),
                out.soil.mc,
                out.soil.roots > 0,
                out.balance,
                out.feasible,
                out.under,
                jnp.sum(perturbation**2),
                out.sink.sum(),
                out.runoff,
                out.drain,
            )

        return jax.lax.scan(step, start, (inputs, planned, errors))

    return jax.jit(jax.vmap(day, in_axes=(0, None, 0)))


def support_trace(reference, roots):
    import numpy as np

    different = (roots != reference).any(-1)
    return dict(
        differing_steps=(np.flatnonzero(different) + 1).tolist(),
        end_layers=(np.flatnonzero(roots[-1]) + 1).tolist(),
    )


def isolate(f, net, budget, *, same_amount=False):
    """All ten individual and complementary changes on day 6 at its original entry."""
    import jax
    import numpy as np

    from .causal_water import Soil

    d = 5
    patterns = {"zero": np.zeros(10), "all": np.ones(10)}
    for i, unit in enumerate(np.eye(10)):
        patterns[f"only_{i + 1}"] = unit
        patterns[f"except_{i + 1}"] = 1 - unit
    cases = {f"{sign:+g}_{key}": sign * v for sign in (0.01, -0.01) for key, v in patterns.items()}
    errors = np.broadcast_to(np.stack(list(cases.values()))[:, None, :], (len(cases), 48, 10))
    start = Soil(*(np.repeat(f[k][d, 0][None], len(cases), axis=0) for k in ("inlet_mc", "inlet_roots", "inlet_us")))
    evolve = make_day(f["dz"][d, 0], f["zz"][d, 0], False, same_amount=same_amount)
    inputs = (net[d], f["transpir"][d], budget[d], f["potential"][d], f["frac_bare"][d], f["vegtot"][d])
    _, values = jax.device_get(evolve(start, inputs, errors))
    verify(values[4].all() and peak(values[3]) < 1e-8, "single face budgets")
    ref = f["roots"][d] > 0
    result = {key: support_trace(ref, roots) for key, roots in zip(cases, values[2], strict=True)}
    for key, sq in zip(cases, values[6], strict=True):
        result[key]["rms_vector_mm"] = float(np.sqrt(sq.mean()))
    verify(all(not v["differing_steps"] for k, v in result.items() if k.endswith("_zero")), "single face control")
    return result


def diagnose(f, out, gpp):
    import numpy as np

    h, mc, roots, balance, feasible, under, squared, take, runoff, drain = out
    mismatch = (h > 1e-8) != (f["humrel"] > 1e-8)
    root_diff = (roots[:, -1] != (f["roots"][:, -1] > 0)).any(-1)
    error = (gpp - f["gpp"]).sum(1)
    flips = np.flatnonzero(root_diff)
    return dict(
        day6=support_trace(f["roots"][5] > 0, roots[5]),
        actual_rms_mm=float(np.sqrt(squared.mean() / 10)),
        max_mc=peak(mc - f["final_mc"]),
        max_h=peak(h - f["humrel"]),
        max_step_residual_mm=peak(balance),
        max_day_residual_mm=peak(balance.sum(1)),
        infeasible_steps=int((~feasible).sum()),
        under_errors=int((under != f["under"]).sum()),
        gate_steps=int(mismatch.sum()),
        light_gate_steps=int((mismatch & (f["swdown"] > 1e-8)).sum()),
        root_days=int(root_diff.sum()),
        first_root_day=int(flips[0] + 1) if flips.size else None,
        last_root_day=int(flips[-1] + 1) if flips.size else None,
        root_days_after_6=int(root_diff[6:].sum()),
        gpp_abs_after_6=float(abs(error[6:]).sum()),
        signed_gpp_after_6=float(error[6:].sum()),
        gpp_sum=float(gpp.sum()),
        gpp_abs_days=float(abs(error).sum()),
        gpp_peak_day=peak(error),
        gpp_relative_abs_days=float(abs(error).sum() / f["gpp"].sum()),
        signed_take_gap_mm=float((take - f["sink"].sum(-1)).sum()),
        signed_runoff_gap_mm=float((runoff - f["runoff"]).sum()),
        signed_drain_gap_mm=float((drain - f["drain"]).sum()),
    )


def run(args):
    start = time.perf_counter()
    proc = pin(args.cpu)
    import jax
    import numpy as np

    import jax_orchidee

    from .canopy_cost import capture, prepare
    from .causal_water import Soil
    from .delivery_feedback import canopy
    from .interface_resolution import calculate, environment

    verify(jax.default_backend() == "cpu" and jax.config.x64_enabled and proc.cpu_affinity() == [args.cpu], "CPU x64")
    frames, _, _, _, template_hash = capture(args.root)
    template = prepare(frames)
    c3 = jax.jit(jax.vmap(canopy, in_axes=(0, None)))
    report = dict(
        command=sys.argv,
        python=sys.executable,
        module=jax_orchidee.__file__,
        head=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        template=template_hash,
        cpu=args.cpu,
        jax=jax.__version__,
        numpy=np.__version__,
        seed=args.seed,
        scripts={
            name: sha(Path(__file__).with_name(name).read_bytes())
            for name in ("ledger_sensitivity.py", "stage_replay.py", "ledger_events.py", "water_ledger.py")
        },
        sites={},
    )
    args.output.mkdir(exist_ok=False, parents=True)
    for site in ("109", "359"):
        path = args.source / (site + "-boundary")
        f, meta = load(path, site)
        net, _ = validate(f)
        env = environment(f)
        budget = f["tmcint"] - f["tmc_dummy"] - f["flux_bottom"]
        conditions = (net, f["transpir"], budget, f["potential"], f["frac_bare"], f["vegtot"])
        names, errors = disturbances(len(net), args.seed)
        initial = Soil(
            *(np.repeat(f[k][0, 0][None], len(names), axis=0) for k in ("inlet_mc", "inlet_roots", "inlet_us"))
        )
        info = report["sites"][site] = dict(
            capture=sha((path / "run.json").read_bytes()), frames=meta["frames"], original_gpp=float(f["gpp"].sum())
        )
        if site == "109":
            info["single_face_day6"] = isolate(f, net, budget)
            info["equal_mm_day6"] = isolate(f, net, budget, same_amount=True)
        for online in (False, True):
            mode = "half_hour" if online else "daily"
            evolve = make_day(f["dz"][0, 0], f["zz"][0, 0], online)
            state = initial
            history = []
            for i in range(len(net)):
                state, values = evolve(state, tuple(a[i] for a in conditions), errors[i])
                history.append(jax.device_get(values))
            data = jax.tree.map(lambda *vs: np.stack(vs, axis=1), *history)
            verify(all(np.isfinite(x).all() for x in data), "finite")
            rows = info[mode] = {}
            for i, name in enumerate(names):
                out = tuple(a[i] for a in data)
                gpp = calculate(c3, dict(env, humrel=out[0]), template)
                rows[name] = diagnose(f, out, gpp)
                row = rows[name]
                verify(row["max_step_residual_mm"] < 1e-8, row)
                if name == "zero":
                    verify(
                        not any(row[k] for k in ("infeasible_steps", "gate_steps", "root_days", "under_errors")), row
                    )
                    verify(max(row[k] for k in ("max_mc", "max_h", "gpp_peak_day")) < 1e-8, row)
                print(
                    site,
                    mode,
                    name,
                    row["root_days"],
                    row["light_gate_steps"],
                    row["gpp_relative_abs_days"],
                    flush=True,
                )
    report.update(
        cpu_s=time.process_time(), wall_s=time.perf_counter() - start, peak_mib=proc.memory_info().peak_wset / 2**20
    )
    (args.output / "run.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("root", "source", "output"):
        parser.add_argument("--" + flag, type=Path, required=True)
    parser.add_argument("--cpu", type=int, default=6)
    parser.add_argument("--seed", type=int, default=20261218)
    run(parser.parse_args())
