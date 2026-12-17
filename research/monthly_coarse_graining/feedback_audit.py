"""Isolate feedback through live mass from changes in GPP on the existing CPU reference."""

import argparse
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from .audit_v6 import CPU, SITES, digest, maxabs, require, write_csv
from .carbon_pilot import biomass, day, simulate
from .feedback import canopy, feedback_day, load_pair, maintenance
from .pilot_data import WINDOWS
from .response_audit import NAMES, PARAMS, monthly, read_ordinary
from .validate_pilot import errors


def trajectory(s, p, x, step):
    def advance(state, row):
        new, budget = step(state, row, p)
        return new, (new, budget)

    return jax.lax.scan(advance, s, x)[1]


def measures(s, p, x, step):
    states, b = trajectory(s, p, x, step)
    return jnp.column_stack(
        (x[:, 0], b.npp, jax.vmap(biomass)(states), b.maintenance, b.growth, states[:, 0], states[:, 5])
    )


def check_window(name, fixed, w, v):
    state = w.states
    parts = jax.vmap(maintenance, (0, 0, 0, None))(state[:-1, :12], w.forcing[:, 1], w.forcing[:, 2], w.params[2])
    part_error = maxabs(np.asarray(parts) - fixed.forcing[:, 1:13])
    require(part_error < 1e-11, "subdaily temperature aggregation")
    states, b = jax.device_get(jax.jit(trajectory, static_argnums=3)(state[0], w.params, w.forcing, feedback_day))
    start = np.vstack([state[0], states[:-1]])
    e = errors(start, states, b, w, state[1:])
    ends, metrics = jax.device_get(
        jax.jit(lambda s, p, x: simulate(s, p, x, daily_step=feedback_day))(*w.inputs(len(w.lengths)))
    )
    np.testing.assert_allclose(ends, state[w.lengths.cumsum()], rtol=0, atol=1e-9)
    cuts = np.r_[0, w.lengths.cumsum()]
    for i, (lo, hi) in enumerate(zip(cuts, cuts[1:])):
        np.testing.assert_allclose(metrics[i, 2], w.reference["npp"][lo:hi].sum(), rtol=0, atol=1e-9)
    vm = jax.vmap(canopy, (0, None))(states, v)
    v_error = maxabs(np.asarray(vm[:, 1]) - w.reference["vcmax"])
    require(v_error < 1e-10, "post-update Vcmax")
    # diffuco_trans_co2:2215,2524. Only count changes of the geometric layer mask.
    depth = np.arange(20) * 0.15
    levels = 12 * np.expm1(depth) / np.expm1(3.0)
    lai = start[:, 0] * 0.0153

    def count(a):
        return np.searchsorted(levels, a, side="right")

    layers = count(lai)
    crossing = {}
    for percent in (1, 5):
        up = count(lai * (1 + percent / 100)) != layers
        down = count(lai * (1 - percent / 100)) != layers
        crossing.update({f"up{percent}": up.sum(), f"down{percent}": down.sum(), f"either{percent}": (up | down).sum()})
    return dict(
        window=name,
        days=len(states),
        demand_error=part_error,
        vcmax_error=v_error,
        layer_switches=np.count_nonzero(np.diff(layers)),
        **crossing,
        **e,
    )


def directions(root, fixed, w):
    folder = root / "outputs/reviews/main-physics-20261213/pft14-gradient-cpu-handoff/annual"
    inputs = []

    def read(file):
        raw = (folder / file).read_bytes()
        inputs.append(dict(file=file, sha256=digest(raw)))
        return json.loads(raw)

    design = read("ad/design.json")
    require(
        design["production_commit"] == CPU and design["site"] == SITES[2] and design["year"] == 1963, "CPU reference"
    )
    ordinary = read_ordinary(read, design)
    names = ("alloc_min", "residence_time", "maint_resp_slope_c")
    require(all(design["parameters"][k]["value"] == w.params[i] for i, k in enumerate(names)), "drivers")
    report = read("ad/run/annual-jvp.json")["directions"]
    # Tangent experiment only. Never add a full GPP response to a state-dependent GPP.
    rows = []
    values = []
    for window, step, models in ((fixed, day, ["fixed"]), (w, feedback_day, ["resp", "resp_plus_given_gpp"])):
        s, p, x = window.states[0], window.params, window.forcing

        def evaluate(params, gpp):
            return measures(s, params, jnp.asarray(x).at[:, 0].set(gpp), step)

        def derivative(dparams, dgpp):
            return jax.jvp(evaluate, (jnp.asarray(p), jnp.asarray(x[:, 0])), (dparams, dgpp))

        calc = jax.jit(derivative)
        for param in PARAMS:
            progress = read("ad/run/" + param + "-progress.json")
            true = np.asarray(progress["daily_jvp"])
            np.testing.assert_allclose(progress["daily_primal"], ordinary["base"], rtol=0, atol=2e-9)
            annual = [report[param]["annual_mean_direction"][k] for k in NAMES]
            np.testing.assert_allclose(true.mean(0), annual, rtol=0, atol=2e-12)
            for model in models:
                dp = np.array([float(param == k) for k in names[: len(p)]])
                g = true[:, 0] if model == "resp_plus_given_gpp" else np.zeros(365)
                y, response = jax.device_get(calc(dp, g))
                np.testing.assert_allclose(y, ordinary["base"], atol=2e-9, rtol=0)
                require(np.isfinite(response).all(), "annual derivative")
                delta = monthly(response) - monthly(true)
                for i, k in enumerate(NAMES):
                    rows.append(
                        dict(
                            model=model,
                            param=param,
                            field=k,
                            estimated=response[:, i].mean(),
                            cpu=annual[i],
                            error=response[:, i].mean() - annual[i],
                            max_month_abs=maxabs(delta[:, i]),
                        )
                    )
                    for j in range(12):
                        values.append(dict(model=model, param=param, field=k, month=j + 1, error=delta[j, i]))
    return rows, values, list({r["file"]: r for r in inputs}.values())


def long_chain(fixed, w):
    rows = []
    for window, step in ((fixed, day), (w, feedback_day)):
        s, p, x = window.inputs(60)

        def end(delta):
            initial = s + delta[0] * jnp.eye(21)[5]
            params = p * (1 + delta[1 : 1 + len(p)])
            inputs = jnp.asarray(x).at[0, 0, 0].add(delta[-1])
            stocks, metrics = simulate(initial, params, inputs, remat=True, daily_step=step)
            return jnp.append(biomass(stocks[-1]), metrics[:, 2].sum())

        center = jnp.zeros(len(p) + 2)
        jac = jax.jit(jax.jacrev(end))(center)
        forward = jax.jit(end)
        for i, k in enumerate(
            ["initial_root", "alloc_min", "residence_time"]
            + (["maint_resp_slope_c"] if len(p) == 3 else [])
            + ["first_day_gpp"]
        ):
            scale = p[i - 1] if 1 <= i <= len(p) else 1.0
            for rel in (1e-4, 1e-5, 1e-6):
                h = rel * (s[5] if i == 0 else 1.0)
                delta = center.at[i].set(h)
                slope = (forward(delta) - forward(-delta)) / (2 * h)
                for j, field in enumerate(("AGB", "BGB", "sum_npp")):
                    rows.append(
                        dict(
                            model="fixed" if step == day else "resp",
                            param=k,
                            field=field,
                            step=rel,
                            reverse=jac[j, i] / scale,
                            central=slope[j] / scale,
                            abs_error=abs(jac[j, i] - slope[j]) / scale,
                        )
                    )
        require(np.isfinite(jac).all(), "five year gradient")
    return rows


def main(root, archive, output):
    jax.config.update("jax_enable_x64", True)
    require(jax.default_backend() == "cpu", "backend")
    output.mkdir(parents=True, exist_ok=False)
    results = []
    for name in WINDOWS:
        fixed, w, v = load_pair(root, archive, name)
        results.append(check_window(name, fixed, w, v))
        if name == "ordinary":
            annual, months, inputs = directions(root, fixed, w)
            write_csv(output / "annual.csv", annual)
            write_csv(output / "monthly_errors.csv", months)
            write_csv(output / "cpu_inputs.csv", inputs)
        if name == "transition":
            long_pair = (fixed, w)
        print(name, results[-1]["stock"], flush=True)
    write_csv(output / "checks.csv", results)
    write_csv(output / "long_chain.csv", long_chain(*long_pair))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for opt in ("root", "archive", "output"):
        parser.add_argument("--" + opt, type=Path, required=True)
    args = parser.parse_args()
    main(args.root, args.archive, args.output)
