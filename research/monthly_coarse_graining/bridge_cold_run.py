"""Run either autonomous column from clock zero. No native or C108 state reader."""

import argparse
import os
import traceback
from pathlib import Path
from time import perf_counter, process_time

import numpy as np

from . import bridge_cold_input as inputs
from . import bridge_cold_native as native
from .delivery_capture import sha, verify
from .fit_horizon import write
from .fit_water import identity, scripts
from .memory_inputs import runtime

FIT = native.BASE / "bridge_644ca7bf/expand/fit/43"
MODEL = dict(
    report="d06bc361044b6fa3fbf311174110eb6d47ce2f2369a3ee7128799542d5827382",
    weights="9de917045a5810c4b825cc748bef1c26afce6e805f8d7e8faabb18a5a733721e",
    step=1450,
    network=dict(seed=43, width=24, memory=48),
)
KINDS = ("physical", "hybrid")


def options(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "cache", "output", "case"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--site", choices=native.SITES, required=True)
    parser.add_argument("--cpu", type=int, required=True)
    parser.add_argument("--kind", choices=KINDS, required=True)
    parser.add_argument("--years", type=int, choices=(2, 50), required=True)
    return parser.parse_args(argv)


def sources():
    from . import compact_package as package

    return scripts(
        (
            *package.SOURCES,
            *inputs.SOURCE,
            "daily_run",
            "daily_boundary",
            "daily_canopy",
            "daily_reduced",
            "root_replay",
            "rooted_boundary",
            "rooted_model",
            "shared_fit",
            "bridge_cold_model",
            "bridge_cold_run",
        )
    )


def frozen(root):
    import jax

    from . import rooted_boundary as decoder

    verify(sha((root / FIT / "run.json").read_bytes()) == MODEL["report"], "expected exact B15 fit")
    p, norm, actual = decoder.load_fit(root / FIT, MODEL["step"])
    verify(actual == MODEL and sum(x.size for x in jax.tree.leaves(p)) == 34512, "frozen decoder")
    return p, norm


def ledger(fields, amount):
    """The native ten-field ledger. The only permitted source is first midnight."""
    a = fields["obs"]
    n = len(a)
    verify(a.shape == (n, 6) and n > 0 and np.isfinite(amount) and amount > 0, "carbon input")
    source = np.zeros(n)
    source[0] = amount
    return np.column_stack((a, fields["carbon.live_carbon"], source, fields["carbon.death"], fields["carbon.turnover"]))


def audit(kind, fields, after_one, final, amount):
    """Recompute the zero-entry budget, then apply the original gates from day 2."""
    from . import compact_run, daily_run, hybrid_run

    n = len(fields["clock"])
    verify(kind in KINDS and n >= 2 and int(after_one.clock) == 48 and int(final.clock) == n * 48, "endpoints")
    np.testing.assert_array_equal(fields["clock"], 48 * np.arange(1, n + 1))
    verify(all(len(x) == n and np.isfinite(x).all() for x in fields.values()) and fields["carbon.valid"].all(), "daily")
    np.testing.assert_array_equal(fields["obs"][0, [0, 1, 4, 5]], 0)
    np.testing.assert_allclose(after_one.plant.carbon[:12].sum(), fields["carbon.live_carbon"][0], rtol=0, atol=1e-10)
    for i, key in enumerate(("gpp", "npp", "agb", "bgb", "resp_maint", "resp_growth")):
        np.testing.assert_array_equal(fields["obs"][:, i], fields["carbon." + key])
    data = ledger(fields, amount)
    result = hybrid_run.audit(data, 0.0)
    actual = np.diff(np.r_[0.0, data[:, 6]]) - data[:, 7] - data[:, 1] + data[:, 8] + data[:, 9]
    np.testing.assert_allclose(actual, fields["carbon.balance"], rtol=0, atol=1e-8)
    tail = {k: v[1:] for k, v in fields.items()}
    if kind == "physical":
        check = compact_run.audit(tail, after_one, final, 1, 1961)
        for k in ("soil", "canopy", "evaporation", "energy"):
            x = float(abs(fields["ledger." + k]).max())
            verify(x < (1e-7 if k == "energy" else 1e-8), "cold physical closure " + k)
            result["closure"][k] = x
        result["min_soil_K"] = float(fields["ledger.heat_min"].min())
    else:
        check = daily_run.audit(tail, after_one, final)
        verify(fields["active"][0] == 0 and fields["min_q"][0] >= 0, "first-day hybrid")
        result["min_predicted_diag_K"] = float(fields["min_soil"].min())
    result.update(last_clock=check["last_clock"], amount=float(amount), days=n)
    return result


def simulate(start, days, kind, weights, record, folder):
    """Two executions differ only in the final number of complete years.

    Clock 1..48 is special, 49..17520 is ordinary. Subsequent years use one
    compiled scan repeatedly, passing its complete device state unchanged.
    """
    import jax

    from . import bridge_cold_model as cold
    from . import compact_model, compact_run
    from . import compact_package as pkg

    site, column, params, seed = (start[k] for k in ("site", "column", "params", "seed"))
    verify(kind in KINDS and len(weights) == (0 if kind == "physical" else 2), "model mode")
    n = len(days.end_clock)
    verify(n in (730, 18250) and int(column.clock) == 0 and seed.shape == (21,), "trajectory scope")
    np.testing.assert_array_equal(days.end_clock, 48 * np.arange(1, n + 1))
    np.testing.assert_array_equal(days.new_year, np.arange(n) % 365 == 0)
    first, follow = (
        (cold.physical_first, compact_model.integrate)
        if kind == "physical"
        else (cold.hybrid_first, cold.hybrid_continue)
    )
    builds, calls, files = record["builds"], record["calls"], record["files"]

    def save(name, x):
        files[name] = pkg.save_npz(folder / (name + ".npz"), pkg.flatten(x))

    def invoke(key, fn, args):
        if key not in compiled:
            compiled[key], builds[key] = compact_run.compile_checked(fn, *args)
        y, timing = compact_run.execute(compiled[key], *args)
        calls.append(dict(kernel=key, clock=int(y[0].clock), **timing))
        return y

    compiled = {}
    day = jax.tree.map(lambda x: x[0], days)
    first_state, one, detail = invoke("cold", first, (site, column, params, seed, day, *weights))
    save("step1" if kind == "physical" else "day1_decode", detail)
    save("day1", dict(column=first_state))
    total = [jax.tree.map(lambda x: x[None], one)]
    state = first_state
    print("cold", kind, np.asarray(one.obs), flush=True)
    for i in range(n // 365):
        lower = max(1, 365 * i)
        upper = 365 * (i + 1)
        verify(int(state.clock) == 48 * lower, "continuous input")
        block = jax.tree.map(lambda x: x[lower:upper], days)
        state, daily = invoke(str(upper - lower), follow, (site, state, params, block, *weights))
        verify(int(state.clock) == 48 * upper, "continuous output")
        total.append(daily)
        if i in (0, 1, n // 365 - 1):
            save(str(1961 + i), dict(column=state))
        if i <= 1 or (i + 1) % 10 == 0:
            print("through", 1961 + i, np.asarray(daily.obs[-1, 2:4]), calls[-1]["wall_s"], flush=True)
    fields = pkg.flatten(jax.tree.map(lambda *x: np.concatenate(x, axis=0), *total))
    record.update(audit=audit(kind, fields, first_state, state, float(seed[:12].sum())))
    files["daily"] = pkg.save_npz(folder / "daily.npz", fields)
    readback = pkg.read_npz(folder / "daily.npz", files["daily"])
    verify(set(fields) == set(readback), "output schema")
    for k, v in fields.items():
        np.testing.assert_array_equal(readback[k], v, err_msg=k)
    for k in ("cpu_s", "wall_s"):
        record["simulate_" + k] = sum(x[k] for x in calls)
        record["build_" + k] = sum(x[t][k] for x in builds.values() for t in ("lower", "compile"))


def run(args):
    t0, c0 = perf_counter(), process_time()
    args.output.mkdir(parents=True, exist_ok=False)
    record = dict(calls=[], builds={}, files={})
    try:
        proc, ident = runtime(args)
        import jax

        record.update(identity(args))
        verify(record["physics"] == native.PHYSICS, "physics source")
        record.update(
            kind=args.kind,
            years=args.years,
            site=args.site,
            runtime=ident,
            xla_flags=os.getenv("XLA_FLAGS"),
            source=sources(),
        )
        start, days, proof = inputs.load(args.root, args.case, args.site, full=args.years == 50)
        weights = () if args.kind == "physical" else frozen(args.root)
        record.update(
            inputs=proof,
            model=MODEL if weights else None,
            params=start["params"].tolist(),
            arjv=float(start["site"].arjv),
        )
        data = jax.block_until_ready(jax.device_put((start, days, weights)))
        record.update(load_cpu_s=process_time() - c0, load_wall_s=perf_counter() - t0)
        write(args.output / "inputs.json", record)
        simulate(data[0], data[1], args.kind, data[2], record, args.output)
        record.update(
            cpu_s=process_time() - c0, wall_s=perf_counter() - t0, peak_mib=proc.memory_info().peak_wset / 2**20
        )
        write(args.output / "run.json", record)
        write(args.output / "complete.json", dict(report=sha((args.output / "run.json").read_bytes())))
        print(args.site, args.kind, record["audit"], record["simulate_wall_s"], flush=True)
    except Exception:
        record.update(trace=traceback.format_exc(), wall_s=perf_counter() - t0)
        write(args.output / "failure.json", record)
        raise


if __name__ == "__main__":
    run(options())
