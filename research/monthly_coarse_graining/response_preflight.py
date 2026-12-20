"""Controls for the first rooted response-pair experiment. No optimizer steps."""

import json
from functools import partial
from pathlib import Path
from time import perf_counter, process_time

import numpy as np

from . import checked_fit, compact_package, process_fit, shared_score
from . import response_pair as study
from .compact_run import compile_checked, execute, measured
from .delivery_capture import sha, verify
from .fit_horizon import write
from .fit_water import scripts


def reference_delta(obs, truth):
    """Independent NumPy readout, aggregating each trajectory *before* subtracting."""
    tables = [shared_score.periods(x) for x in (*obs, *truth)]
    result = []
    for j, (pred0, pred1, ref0, ref1) in enumerate(zip(*tables, strict=True)):
        z = ((pred1 - pred0) - (ref1 - ref0)) / max(shared_score.rms(ref0), shared_score.FLOOR[j])
        result.append(np.mean(np.where(np.abs(z) <= 1, 0.5 * z**2, np.abs(z) - 0.5)))
    return np.asarray(result)


def vector(g):
    import jax

    values = np.concatenate([np.asarray(x).ravel() for x in jax.tree.leaves(g)])
    verify(values.shape == (34512,) and np.isfinite(values).all(), "full network gradient")
    return values


def forward(p, norm, site, state, params, days):
    from . import signed_rooted

    return signed_rooted.integrate(site, state, params, days, p, norm)[1].obs


def original_control(data, initial, draws, record):
    """Call the unmodified, checked control separately, once for each arm."""
    import jax

    fn = partial(checked_fit.objective, mode="checked_control")
    grad = jax.value_and_grad(checked_fit.preserve_checks(fn), has_aux=True)
    stats, parts, gradients, values, forecasts = [], [], [], [], []
    site, shift = study.CONTROL
    for arm in ("base", shift):
        item, _ = process_fit.labels(data, site, arm)
        args = jax.device_put((*initial, *item, draws[site + "/" + arm]))
        inputs = args[:6]
        if arm == "base":
            exe, record["reference_build"] = compile_checked(grad, *args)
            sim, record["forecast_build"] = compile_checked(forward, *inputs)
        ((loss, (terms, summary)), g), timing = execute(exe, *args)
        obs, run_time = execute(sim, *inputs)
        record[arm] = dict(value=float(loss), gradient=timing, simulation=run_time)
        gradients.append(vector(g))
        parts.append(np.asarray(terms)[:15])
        stats.append(np.asarray(summary)[:9])
        values.append(float(loss))
        forecasts.append(np.asarray(obs))
        print(arm, float(loss), timing, flush=True)
    return dict(
        arms=np.stack(forecasts),
        stats=np.concatenate(stats),
        parts=np.concatenate(parts),
        value=np.array((values[0] + 4 * values[1]) / 5),
        gradient=(gradients[0] + 4 * gradients[1]) / 5,
    )


def run(args):
    proc, r, data, begin, initial, tasks = study.setup(args)
    import jax
    import jax.numpy as jnp

    verify(args.resume is None, "do not resume a preflight")
    dest = args.output
    dest.mkdir(exist_ok=False, parents=True)
    r.update(schedule=sha(json.dumps(tasks).encode()), pair=study.CONTROL, comparisons={})
    r["legacy"], draws = checked_fit.receipt(args.pilot, r)
    raw = original_control(data, initial, draws, r)
    inputs = jax.device_put((*initial, *study.pair(data, *study.CONTROL, 0.0)))
    oracle = reference_delta(raw["arms"], np.asarray(inputs[-2].obs))
    raw["delta"] = oracle
    raw["parts"] = np.concatenate((raw["parts"], oracle))
    fn = jax.value_and_grad(checked_fit.preserve_checks(study.objective), has_aux=True)
    exe, r["pair_build"] = compile_checked(fn, *inputs)
    print("paired gradient compiled", r["pair_build"], flush=True)
    errors = []
    for mode, weight in study.MODES.items():
        args_for_mode = (*inputs[:-1], jnp.asarray(weight, dtype=jnp.float64))
        ((value, (parts, stats)), grad), timing = execute(exe, *args_for_mode)
        raw[mode + "_gradient"] = vector(grad)
        predicted = dict(value=value, parts=parts, stats=stats)
        expected = dict(value=raw["value"] + weight * oracle.mean(), parts=raw["parts"], stats=raw["stats"])
        if weight == 0:
            predicted["gradient"] = raw[mode + "_gradient"]
            expected["gradient"] = raw["gradient"]
        comparison = {}
        for key, v in predicted.items():
            x = np.asarray(v)
            verify(np.isfinite(x).all() and x.shape == expected[key].shape, "invalid paired control")
            diff = float(np.max(np.abs(x - expected[key])))
            errors.append(diff)
            comparison[key] = diff
            np.testing.assert_allclose(x, expected[key], atol=1e-8, rtol=0)
        r["comparisons"][mode] = dict(absolute=comparison, loss=float(value), timing=timing)
        print(mode, comparison, flush=True)
    diff = raw["pair_delta_gradient"] - raw["pair_zero_gradient"]
    r.update(
        max_abs=max(errors),
        n_gradient=diff.size,
        effect_norm=float(np.linalg.norm(diff)),
        control_norm=float(np.linalg.norm(raw["pair_zero_gradient"])),
        response_terms=oracle.tolist(),
    )
    verify(np.isfinite(r["effect_norm"]) and r["effect_norm"] > 0, "no gradient from response")
    # Same compiled reverse pass on an invalid root configuration. No optimizer call.
    site = inputs[2]
    invalid = site._replace(heat=site.heat._replace(njsc=jnp.zeros_like(site.heat.njsc)))
    (err, _), timing = measured(lambda: jax.block_until_ready(exe(*inputs[:2], invalid, *inputs[3:])))
    message = err.get()
    r.update(rejected=bool(message and "USDA2" in message), invalid=dict(message=message, timing=timing))
    verify(r["rejected"], "invalid input escaped checked AD")
    verify(scripts(study.SOURCES) == r["source"] and sha(study.PLAN.read_bytes()) == r["plan"], "preflight changed")
    r["comparison"] = compact_package.save_npz(dest / "comparison.npz", raw)
    for key, v in compact_package.read_npz(dest / "comparison.npz", r["comparison"]).items():
        np.testing.assert_array_equal(v, raw[key])
    r.update(
        wall_s=perf_counter() - begin[0],
        cpu_s=process_time() - begin[1],
        peak_mib=proc.memory_info().peak_wset / 2**20,
    )
    write(dest / "run.json", r)
    write(dest / "complete.json", dict(run=sha((dest / "run.json").read_bytes())))
    print("verified", study.receipt(dest, r, tasks), r["cpu_s"], r["effect_norm"], flush=True)


if __name__ == "__main__":
    cli = study.parser()
    cli.add_argument("--pilot", required=True, type=Path)
    run(cli.parse_args())
