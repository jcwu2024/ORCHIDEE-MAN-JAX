"""Four-factor conditional boundary substitution on selected training sites."""

import argparse
import json
import math
import os
from pathlib import Path
from time import perf_counter, process_time

import numpy as np

from . import compact_package as package
from . import daily_fit as fit
from . import daily_run as forward
from . import shared_data as shared
from . import shared_score
from .compact_run import compile_checked, execute
from .compact_score import metrics
from .delivery_capture import sha, verify
from .fit_horizon import write
from .fit_water import identity, scripts
from .memory_inputs import runtime
from .shared_assess import SOURCES as ASSESS_SOURCES
from .shared_assess import protocol, provenance

SITES = ("109.0-107.0", "331.0-067.0", "249.0-111.0", "021.0-111.0")
FACTORS = ("humrel", "qsurf", "growth", "soil")
ARMS = fit.FIT_ARMS
DAYS = 2190
BLOCK = 1095
ALL = (1 << len(FACTORS)) - 1


def mask_of(bits):
    return np.array([bool(bits & (1 << i)) for i in range(len(FACTORS))])


def select_fields(predicted, truth, mask):
    import jax.numpy as jnp

    from .daily_boundary import Fields

    # Soil temperature and humidity diagnostics are deliberately grouped.
    return Fields(*(jnp.where(mask[i], t, p) for i, p, t in zip((0, 1, 2, 3, 3), predicted, truth, strict=True)))


def teacher_ends(z, initial):
    """Archive h/q are source entries; use their original step-end alignment."""
    from .daily_boundary import Fields

    for name in ("humrel", "qsurf"):
        np.testing.assert_array_equal(z[name][0, 0], getattr(initial.fast, name))
        np.testing.assert_array_equal(z[name][1:, 0], z["next_" + name][:-1])

    def ends(name):
        return np.concatenate((z[name][:, 1:], z["next_" + name][:, None]), axis=1)

    return Fields(ends("humrel"), ends("qsurf"), z["growth"], z["stempdiag"], z["shumdiag"])


def block(site, initial, params, days, p, norm, teacher, mask):
    import jax
    import jax.numpy as jnp
    from jax.experimental import checkify

    from . import daily_boundary as net
    from . import daily_reduced as model

    encoded = model.encode(p, norm, days)

    def step(old, data):
        day, truth = data
        state = model.opening(site, old, day)
        features = net.dawn(site, state.plant, state.inundation, day.new_year)
        memory, prediction = net.decode(p, norm, state.memory, features, day.code, day.air.qair)
        used = select_fields(prediction.end, truth, mask)
        checkify.check(
            jnp.all(jnp.isfinite(memory))
            & jnp.all(jnp.isfinite(used.qsurf))
            & (jnp.min(used.qsurf) >= 0.0)
            & jnp.all(jnp.isfinite(used.humrel)),
            "invalid fast state at {clock}",
            clock=day.end_clock,
        )
        fields = net.inlet(used, state.humrel, state.qsurf)
        plant, rec, _ = model.living(site, state, params, day, fields)
        new = model.State(plant, memory, used.humrel[-1], used.qsurf[-1], state.inundation, day.end_clock)
        # Track unused raw decoder invalidity without feeding it into the
        # physically substituted path. At mask zero the check is original.
        raw_invalid = jnp.stack(
            (
                jnp.any(~jnp.isfinite(prediction.end.humrel)),
                jnp.any(~jnp.isfinite(prediction.end.qsurf) | (prediction.end.qsurf < 0.0)),
            )
        )
        return new, (rec, plant.carbon, raw_invalid)

    return jax.lax.scan(step, initial, (encoded, teacher))


def simulated(case, params, p, norm, teacher, bits, cache):
    """Use the same 1095-day continuous chunks as the existing Daily evaluator."""
    import jax

    from . import daily_reduced as model

    initial = model.begin(p, case.state)
    state = initial
    rows = []
    timing = []
    builds = {}
    for start in range(0, DAYS, BLOCK):
        sl = slice(start, start + BLOCK)
        days, truth = jax.tree.map(lambda a: a[sl], (case.days, teacher))
        args = jax.block_until_ready(jax.device_put((case.site, state, params, days, p, norm, truth, mask_of(bits))))
        leaves, tree = jax.tree.flatten(args)
        key = (tree, tuple((x.shape, x.dtype, x.weak_type) for x in leaves))
        if key not in cache:
            exe, build = compile_checked(block, *args)
            cache[key] = exe
            builds[str(len(cache))] = build
        (state, result), time = execute(cache[key], *args)
        rows.append(jax.device_get(result))
        timing.append(time)
    daily, carbon, invalid = jax.tree.map(lambda *x: np.concatenate(x, axis=0), *rows)
    final = jax.device_get(state)
    fields = package.flatten(daily)
    checks = forward.audit(fields, jax.device_get(initial), final)
    return (
        fields,
        carbon,
        final,
        dict(
            **checks,
            raw_invalid_days=dict(humrel=int(invalid[:, 0].sum()), qsurf=int(invalid[:, 1].sum())),
            timing={k: sum(t[k] for t in timing) for k in ("cpu_s", "wall_s")},
            builds=builds,
        ),
    )


def compare_fields(reference, actual):
    """Check the common daily packet; the raw conductance is a separate diagnostic."""
    verify(set(reference) == set(actual), "daily field set")
    result = {}
    for name, x in reference.items():
        y = actual[name]
        verify(x.shape == y.shape and np.isfinite(x).all() and np.isfinite(y).all(), "finite daily readback")
        if x.dtype.kind in "biu":
            mismatches = int(np.count_nonzero(x != y))
            result[name] = dict(exact=mismatches == 0, mismatches=mismatches, passed=mismatches == 0)
        else:
            delta = np.abs(x - y)
            maximum = float(delta.max(initial=0.0))
            result[name] = dict(max_abs=maximum, exact=bool(np.array_equal(x, y)), passed=maximum <= 1e-8)
    failed = [k for k, v in result.items() if not v["passed"]]
    return dict(
        fields=result,
        failed=failed,
        carbon_and_boundary_passed=not (set(failed) - {"gs_sum"}),
        all_exact=all(v["exact"] for v in result.values()),
    )


def label_packet(z, days):
    reference = {k: z[k] for k in z if k.startswith("carbon.")}
    reference.update(
        obs=z["obs"],
        inundation=z["inundation"],
        clock=z["clock"],
        active=z["active"].sum(axis=1),
        supplied=((z["humrel"] > 1e-8) & (np.asarray(days.air.swdown) > 1e-8)).sum(axis=1),
        h_mean=z["humrel"].mean(axis=1),
        gs_sum=z["gsmean"].sum(axis=1),
        min_q=z["qsurf"].min(axis=1),
        min_soil=z["stempdiag"].min(axis=(1, 2)),
    )
    return reference


def factorial(errors):
    """Complete factorial reduction, exact Shapley and interaction dividends."""
    verify(set(errors) == set(range(ALL + 1)) and np.isfinite(list(errors.values())).all(), "complete factorial errors")
    value = {s: float(errors[0] - errors[s]) for s in range(ALL + 1)}
    dividends = {0: 0.0}
    for s in range(1, ALL + 1):
        dividends[s] = value[s] - sum(dividends[t] for t in range(s) if (t & s) == t)
    phi = {k: sum(v / s.bit_count() for s, v in dividends.items() if s & (1 << i)) for i, k in enumerate(FACTORS)}
    verify(math.isclose(sum(phi.values()), value[ALL], rel_tol=1e-11, abs_tol=1e-10), "Shapley efficiency")
    return dict(
        baseline=errors[0],
        full=errors[ALL],
        reduction=value[ALL],
        shapley=phi,
        singletons={k: dividends[1 << i] for i, k in enumerate(FACTORS)},
        interactions={
            "+".join(k for i, k in enumerate(FACTORS) if s & (1 << i)): v
            for s, v in dividends.items()
            if s.bit_count() > 1
        },
    )


def fit_check(args, roster):
    p, norm, ck = fit.load_fit(args.fit, args.step)
    verify(ck == provenance(args.fit, args.step, roster), "frozen training fit identity")
    raw = (args.baseline / "run.json").read_bytes()
    reference = json.loads(raw)
    complete = json.loads((args.baseline / "complete.json").read_bytes())
    verify(complete == dict(run=sha(raw), group="train"), "completed training evaluation")
    verify(reference["roster"] == roster and reference["freeze"] is None, "training evaluation partition")
    expected = reference["candidate"]
    verify(
        expected["backend"] == "daily" and expected["fit"] == ck and expected["protocol"] == protocol(),
        "matched daily evaluator",
    )
    verify(expected["source"] == scripts(ASSESS_SOURCES), "baseline source changed")
    return p, norm, ck, reference, sha(raw)


def contributions(results):
    complete = {bits: r for bits, r in results.items() if r["status"] == "complete"}
    if set(complete) != set(range(ALL + 1)):
        return None
    fields = {name: {bits: r["score"][name] for bits, r in complete.items()} for name in ("A", "D", "selection")}
    fields["zero_mismatches"] = {
        bits: sum(a["metrics"]["missed_zeros"] + a["metrics"]["false_zeros"] for a in r["arms"].values())
        for bits, r in complete.items()
    }
    fields["base_gpp_abs_error"] = {
        bits: abs(r["arms"]["base"]["metrics"]["metrics"]["GPP"]["difference"]) for bits, r in complete.items()
    }
    fields["base_zero_mismatches"] = {
        bits: r["arms"]["base"]["metrics"]["missed_zeros"] + r["arms"]["base"]["metrics"]["false_zeros"]
        for bits, r in complete.items()
    }
    return {name: factorial(errors) for name, errors in fields.items()}


def evaluate_site(args, case, row, p, norm, reference, cache):
    site = row["site"]
    verify(reference["status"] == "ok" and set(reference["arms"]) == set(ARMS), "complete ordinary baseline")
    results = {bits: dict(arms={}) for bits in range(ALL + 1)}
    physical = {}
    forecasts = {bits: {} for bits in range(ALL + 1)}
    archived = {}
    for name in ARMS:
        params, z = shared.reference(args.panel, row, case, name)
        physical[name] = np.asarray(z["obs"])
        truth = teacher_ends(z, case.state)
        ref = reference["arms"][name]
        verify(ref["status"] == "ok", "ordinary baseline arm")
        np.testing.assert_array_equal(params, ref["parameters"])
        existing = package.read_npz(args.baseline / site / (name + ".npz"), ref["daily"])
        np.testing.assert_array_equal(existing["clock"], z["clock"])
        for bits in range(ALL + 1):
            try:
                fields, carbon, final, checks = simulated(case, params, p, norm, truth, bits, cache)
                obs = fields["obs"]
                result = dict(status="ok", metrics=metrics(physical[name], obs), **checks)
                if bits == 0:
                    result["control"] = compare_fields(existing, fields)
                    original_end = package.read_npz(args.baseline / site / (name + "-end.npz"), ref["final"])
                    forecast_end = package.flatten(dict(column=final))
                    result["control_final"] = compare_fields(original_end, forecast_end)
                elif bits == ALL:
                    result["control"] = compare_fields(label_packet(z, case.days), fields)
                    result["plant_control"] = compare_fields(dict(plant=z["carbon"]), dict(plant=carbon))
                forecasts[bits][name] = obs
                archived[f"{bits:02d}.{name}.obs"] = obs
                results[bits]["arms"][name] = result
            except Exception as exc:
                results[bits]["arms"][name] = dict(status="failed", reason=f"{type(exc).__name__}: {exc}")
        print(
            site,
            name,
            "forecast masks",
            sum(results[b]["arms"][name]["status"] == "ok" for b in range(ALL + 1)),
            flush=True,
        )
        del z, truth, existing
    for bits, result in results.items():
        result["status"] = "complete" if set(forecasts[bits]) == set(ARMS) else "partial"
        if result["status"] == "complete":
            result["score"] = shared_score.score(physical, forecasts[bits])
    for name, obs in physical.items():
        archived["physical." + name + ".obs"] = obs
    archived["clock"] = np.asarray(case.days.end_clock)
    start = results[0]
    end = results[ALL]
    gated = start["status"] == end["status"] == "complete"
    if gated:
        for name in ARMS:
            gated = (
                gated
                and start["arms"][name]["control"]["carbon_and_boundary_passed"]
                and start["arms"][name]["control_final"]["carbon_and_boundary_passed"]
                and end["arms"][name]["control"]["carbon_and_boundary_passed"]
                and end["arms"][name]["plant_control"]["carbon_and_boundary_passed"]
            )
    proof = package.save_npz(args.output / (site + ".npz"), archived)
    return dict(
        status="ok" if gated and all(r["status"] == "complete" for r in results.values()) else "incomplete",
        controls_passed=gated,
        source=row,
        masks=results,
        contributions=contributions(results) if gated else None,
        trajectory_sha256=proof,
    )


def aggregate(sites):
    complete = {site: r for site, r in sites.items() if r["status"] == "ok" and r["contributions"] is not None}
    if not complete:
        return None
    output = {}
    for metric in next(iter(complete.values()))["contributions"]:
        table = [r["contributions"][metric] for r in complete.values()]
        output[metric] = dict(
            mean_baseline=float(np.mean([x["baseline"] for x in table])),
            mean_full=float(np.mean([x["full"] for x in table])),
            mean_shapley={k: float(np.mean([x["shapley"][k] for x in table])) for k in FACTORS},
            mean_singletons={k: float(np.mean([x["singletons"][k] for x in table])) for k in FACTORS},
            mean_interactions={
                k: float(np.mean([x["interactions"][k] for x in table])) for k in table[0]["interactions"]
            },
        )
    return dict(sites=list(complete), metrics=output)


def run(args):
    proc, ident = runtime(args)
    verify(proc.cpu_affinity() == [22] and os.getenv("PJRT_NPROC") == "1", "CPU22 x64 single process")
    verify(
        all(os.getenv(k) == "1" for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")),
        "single thread",
    )
    t, c = perf_counter(), process_time()
    roster = shared.roster(args.panel, "train")
    p, norm, ck, reference, reference_sha = fit_check(args, roster)
    rows = {r["site"]: r for r in roster["rows"]}
    verify(all(rows[s]["status"] == "admitted" for s in SITES), "selected admitted train sites")
    sources = ASSESS_SOURCES + ("train_attribution",)
    record = dict(
        **identity(args),
        runtime=ident,
        source=scripts(sources),
        fit=ck,
        baseline=reference_sha,
        site_order=SITES,
        selection="post-hoc four training sites",
        factors=FACTORS,
        arms=ARMS,
        roster=roster,
        sites={},
        masks={i: [k for j, k in enumerate(FACTORS) if i & (1 << j)] for i in range(ALL + 1)},
    )
    args.output.mkdir(parents=True, exist_ok=True)
    verify(not (args.output / "run.json").exists(), "fresh attribution evidence")
    cache = {}
    for site in SITES:
        case = shared.load_case(args.panel, ident, record["physics"], rows[site])
        result = evaluate_site(args, case, rows[site], p, norm, reference["sites"][site], cache)
        record["sites"][site] = result
        record.update(
            aggregate=aggregate(record["sites"]),
            peak_mib=proc.memory_info().peak_wset / 2**20,
            wall_s=perf_counter() - t,
            cpu_s=process_time() - c,
        )
        verify(record["peak_mib"] < 1.7 * 1024, "1.7 GiB ceiling")
        write(args.output / "run.json", record)
        print(
            site,
            result["status"],
            result["contributions"]["A"]["shapley"] if result["contributions"] else None,
            result["contributions"]["D"]["shapley"] if result["contributions"] else None,
            record["peak_mib"],
            flush=True,
        )
    verify(record["source"] == scripts(sources), "attribution source changed")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "panel", "fit", "baseline", "output", "cache"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--step", type=int)
    p.add_argument("--cpu", type=int, default=22)
    run(p.parse_args())
