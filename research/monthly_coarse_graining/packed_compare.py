"""Interleaved, same-core six-year comparisons of rooted and packed models."""

import argparse
import json
import os
from pathlib import Path
from time import perf_counter, process_time

import numpy as np

from . import compact_package as package
from . import daily_inverse as inverse
from . import daily_run, packed_model, rooted_assess, rooted_boundary, rooted_model, shared_assess, shared_data
from .compact_run import ENV, PARAMS, compile_checked, execute
from .daily_labels import ARMS
from .delivery_capture import sha, verify
from .fit_horizon import write
from .fit_water import identity, scripts
from .memory_inputs import runtime

SOURCES = tuple(
    dict.fromkeys(
        rooted_assess.Rooted.sources + ("packed_roots", "packed_model", "packed_compare", "daily_inverse", "rooted_fit")
    )
)
ARM_NAMES = ("base", "vc90")
DAYS = 2190
BLOCK = 1095


def compare_fields(reference, candidate, *, atol=1e-9, rtol=1e-10):
    """Record full per-field deviations and preserve every failed field."""
    verify(set(reference) == set(candidate), "field names")
    result = {}
    for name, x in reference.items():
        x, y = np.asarray(x), np.asarray(candidate[name])
        verify(x.shape == y.shape and x.dtype == y.dtype, f"layout {name}")
        verify(np.isfinite(x).all() and np.isfinite(y).all(), f"nonfinite {name}")
        if x.dtype.kind in "biu":
            bad = x != y
            gap = 0.0 if not bad.any() else float(np.max(np.abs(x.astype(float) - y.astype(float))))
        else:
            diff = np.abs(x - y)
            gap = float(np.max(diff, initial=0.0))
            bad = diff > atol + rtol * np.abs(x)
        indices = np.argwhere(bad)
        result[name] = dict(
            max_abs=gap,
            failures=int(bad.sum()),
            exact=bool(np.array_equal(x, y)),
            first_failure=indices[0].tolist() if len(indices) else None,
            elements=int(x.size),
        )
    return dict(
        fields=result,
        failures=sum(v["failures"] for v in result.values()),
        max_absolute=max((v["max_abs"] for v in result.values()), default=0.0),
    )


def masks(daily, pred, canopy, initial, days):
    entering = np.concatenate((np.atleast_1d(initial.humrel), np.asarray(pred.end.humrel).reshape(-1)[:-1]))
    entering = entering.reshape((-1, 48))
    return dict(
        zero_gpp=np.asarray(daily.obs)[:, 0] == 0,
        emitted_gate=np.asarray(pred.logit) > 0,
        soil_gate=np.asarray(pred.wet) > 0,
        emitted_supply=np.asarray(pred.end.humrel) > 1e-8,
        entering_supply=(entering > 1e-8) & (np.asarray(days.air.swdown) > 1e-8),
        root_support=np.asarray(pred.roots) != 0,
        assimilation=np.asarray(canopy.assimilate),
        allocation=np.asarray(daily.carbon.limit_w < daily.carbon.limit_n),
    )


def compare_masks(reference, candidate):
    verify(set(reference) == set(candidate), "gate names")
    result = {}
    for name in reference:
        a, b = np.asarray(reference[name]), np.asarray(candidate[name])
        verify(a.shape == b.shape and a.dtype == b.dtype == np.bool_, f"gate layout {name}")
        d = a != b
        days = d.reshape((len(d), -1)).any(axis=1)
        result[name] = dict(
            changes=int(d.sum()),
            days=int(days.sum()),
            first_day=int(np.flatnonzero(days)[0] + 1) if days.any() else None,
        )
    return result


def summarize_samples(samples):
    return {
        name: {key: float(np.median([s[key] for s in rows])) for key in ("cpu_s", "wall_s")}
        for name, rows in samples.items()
    }


def block(module, trace=False):
    def step(site, state, params, days, p, norm):
        return module.scan(site, state, params, module.encode(p, norm, days), p, norm, trace=trace)

    return step


def jacobian_function(module):
    def calculate(q, site, state, params, encoded, p, norm):
        return module.scan(site, state, q * params, encoded, p, norm)[1].obs

    return inverse.matrix(calculate)


def compare_matrix(a, b):
    x, y = np.asarray(a), np.asarray(b)
    verify(x.shape == y.shape == (78, 4) and np.isfinite(x).all() and np.isfinite(y).all(), "jacobian layout")
    gap = np.abs(x - y)
    tolerance = 1e-9 + 1e-8 * np.maximum(np.abs(x), np.abs(y))
    return dict(
        max_abs=float(gap.max()),
        failures=int(np.sum(gap > tolerance)),
        failures_by_axis=np.sum(gap > tolerance, axis=0).tolist(),
        sign_changes=np.sum(np.sign(x) != np.sign(y), axis=0).tolist(),
        relative_l2=[
            float(np.linalg.norm((x - y)[:, i]) / np.linalg.norm(x[:, i])) if np.linalg.norm(x[:, i]) else None
            for i in range(4)
        ],
        exact=bool(np.array_equal(x, y)),
    )


def training_objective(p, norm, site, state, params, days, target, *, packed):
    """Exact rooted_fit coupled objective with a selectable trajectory entry."""
    from . import daily_joint, rooted_fit

    if not packed:
        return rooted_fit.coupled(p, norm, site, state, params, days, target, emphasis=1.0)[0]
    _, (daily, predicted, _) = packed_model.integrate(site, state, params, days, p, norm, trace=True, remat=True)
    main = daily_joint.carbon_terms(daily.obs, target.obs)
    aux = rooted_boundary.losses(predicted, target.end, norm, target.moisture, target.roots)
    return main.mean() + aux.mean()


def training_run(args):
    """One existing 3-year training sample: compare losses and weight gradients."""
    start, cpu = perf_counter(), process_time()
    proc, ident = runtime(args)
    import jax

    from . import daily_fit, daily_joint

    verify(args.prefix == 8 and args.repeats == 3 and len(args.sites) == 1, "single training comparison")
    verify(
        all(os.getenv(k) == "1" for k in ("PJRT_NPROC", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")),
        "single thread",
    )
    roster = shared_data.roster(args.panel, "train", args.prefix)
    rows = {x["site"]: x for x in roster["rows"]}
    code = args.sites[0]
    verify(code in rows and rows[code]["status"] == "admitted", "training site")
    ck = shared_assess.provenance(args.fit, args.step, roster)
    p, norm, loaded = rooted_boundary.load_fit(args.fit, ck["step"])
    verify(loaded == ck, "weights")
    record = dict(
        **identity(args),
        runtime=ident,
        source=scripts(SOURCES),
        roster=roster,
        fit=ck,
        site=code,
        arm="base",
        days=BLOCK,
        repeats=args.repeats,
        status="running",
        environment={k: os.getenv(k) for k in ENV},
        builds={},
    )
    key = shared_assess.fingerprint(
        rooted_assess.Rooted.name, ck, record["physics"], scripts(rooted_assess.Rooted.sources)
    )
    raw = (args.forecast / "run.json").read_bytes()
    forecast = json.loads(raw)
    complete = json.loads((args.forecast / "complete.json").read_bytes())
    verify(
        complete["run"] == sha(raw) and forecast["candidate"] == key and forecast["roster"] == roster,
        "shared forecast provenance",
    )
    case = shared_data.load_case(args.panel, ident, record["physics"], rows[code], count=BLOCK)
    _, z = shared_data.reference(args.panel, rows[code], case, "base")
    sample = daily_fit.sample(case.site, case.state, case.days, z)
    target = daily_joint.Target(z["obs"], sample.target, sample.moisture, sample.roots)
    record.update(
        case=case.origin["case"],
        initial=case.origin["initial"],
        weather=case.origin["weather"],
        target_report=rows[code]["report"],
        target_daily=rows[code]["arms"]["base"],
        forecast_report=sha(raw),
        candidate=key,
    )
    values = jax.block_until_ready(jax.device_put((p, norm, case.site, case.state, case.params, case.days, target)))
    del z, sample, target
    args.output.mkdir(parents=True, exist_ok=False)

    def save():
        record.update(
            cpu_s=process_time() - cpu, wall_s=perf_counter() - start, peak_mib=proc.memory_info().peak_wset / 2**20
        )
        write(args.output / "run.json", record)
        verify(record["peak_mib"] < 2560, "memory ceiling")

    save()
    try:
        exes = {}
        for name, packed in (("original", False), ("packed", True)):

            def loss(*args, _packed=packed):
                return training_objective(*args, packed=_packed)

            exes[name], record["builds"][name] = compile_checked(jax.value_and_grad(loss), *values)
            save()
        for name in exes:
            execute(exes[name], *values)
        samples = {name: [] for name in exes}
        first = {}
        for i in range(args.repeats):
            for name in list(exes) if i % 2 == 0 else list(reversed(exes)):
                out, timing = execute(exes[name], *values)
                out = jax.device_get(out)
                samples[name].append(timing)
                if name in first:
                    jax.tree.map(np.testing.assert_array_equal, first[name], out)
                else:
                    first[name] = out
            save()
        (old_value, old_grad), (new_value, new_grad) = first["original"], first["packed"]
        verify(jax.tree.structure(old_grad) == jax.tree.structure(new_grad), "gradient tree")
        old_leaves, new_leaves = jax.tree.leaves(old_grad), jax.tree.leaves(new_grad)
        old_flat = {f"leaf{i}": np.asarray(x) for i, x in enumerate(old_leaves)}
        new_flat = {f"leaf{i}": np.asarray(x) for i, x in enumerate(new_leaves)}
        comparison = compare_fields(old_flat, new_flat, atol=1e-9, rtol=1e-8)
        loss_gap = float(abs(old_value - new_value))
        record.update(
            samples=samples,
            medians=summarize_samples(samples),
            loss_original=float(old_value),
            loss_packed=float(new_value),
            loss_abs_gap=loss_gap,
            gradients=comparison,
            original_gradient=package.save_npz(args.output / "original_gradient.npz", old_flat),
            packed_gradient=package.save_npz(args.output / "packed_gradient.npz", new_flat),
            status="ok"
            if comparison["failures"] == 0 and np.isclose(old_value, new_value, atol=1e-9, rtol=1e-10)
            else "mismatch",
        )
    except Exception as exc:
        record.update(status="failed", reason=f"{type(exc).__name__}: {exc}")
    verify(record["source"] == scripts(SOURCES), "source changed")
    record["complete"] = True
    save()
    write(args.output / "complete.json", dict(run=sha((args.output / "run.json").read_bytes())))
    print("training reverse", record["status"], record.get("reason", ""), flush=True)
    return record


def run(args):
    start, cpu = perf_counter(), process_time()
    proc, ident = runtime(args)
    import jax

    verify(args.prefix == 8 and args.repeats == 3 and len(set(args.sites)) == len(args.sites), "fixed pilot")
    verify(
        all(os.getenv(k) == "1" for k in ("PJRT_NPROC", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")),
        "single thread",
    )
    roster = shared_data.roster(args.panel, "train", args.prefix)
    rows = {x["site"]: x for x in roster["rows"]}
    verify(args.sites and all(s in rows for s in args.sites), "training sites")
    ck = shared_assess.provenance(args.fit, args.step, roster)
    p, norm, loaded = rooted_boundary.load_fit(args.fit, ck["step"])
    verify(loaded == ck, "weights")
    record = dict(
        **identity(args),
        runtime=ident,
        source=scripts(SOURCES),
        roster=roster,
        fit=ck,
        sites={},
        days=DAYS,
        block=BLOCK,
        repeats=args.repeats,
        arms=list(ARM_NAMES),
        parameter_axes=PARAMS,
        environment={k: os.getenv(k) for k in ENV},
    )
    key = shared_assess.fingerprint(
        rooted_assess.Rooted.name, ck, record["physics"], scripts(rooted_assess.Rooted.sources)
    )
    forecast_raw = (args.forecast / "run.json").read_bytes()
    forecast = json.loads(forecast_raw)
    complete = json.loads((args.forecast / "complete.json").read_bytes())
    verify(
        complete["run"] == sha(forecast_raw) and forecast["candidate"] == key and forecast["roster"] == roster,
        "shared forecast provenance",
    )
    record.update(forecast_report=sha(forecast_raw), candidate=key)
    args.output.mkdir(parents=True, exist_ok=False)
    executables, builds = {}, {}
    q = np.ones(4, dtype=np.float64)

    def memory():
        peak = proc.memory_info().peak_wset / 2**20
        verify(peak < 2560, f"memory ceiling {peak:.1f} MiB")
        return peak

    def save():
        record.update(cpu_s=process_time() - cpu, wall_s=perf_counter() - start, peak_mib=memory(), builds=builds)
        write(args.output / "run.json", record)

    def get(name, function, *values):
        if name not in executables:
            executables[name], builds[name] = compile_checked(function, *values)
            memory()
            save()
        return executables[name]

    def call(exe, *values):
        result, timing = execute(exe, *values)
        memory()
        return result, timing

    save()
    modules = {"original": rooted_model, "packed": packed_model}
    for site in args.sites:
        row = rows[site]
        if row["status"] != "admitted":
            record["sites"][site] = dict(status="physical_" + row["status"], reason=row["reason"])
            save()
            continue
        entry = dict(status="running", arms={})
        record["sites"][site] = entry
        try:
            case = shared_data.load_case(args.panel, ident, record["physics"], row, count=DAYS)
            entry.update(
                case=case.origin["case"],
                initial=case.origin["initial"],
                weather=case.origin["weather"],
                parameters=case.params.tolist(),
            )
            for arm in ARM_NAMES:
                result = dict(status="running")
                entry["arms"][arm] = result
                try:
                    params = case.params * np.asarray(ARMS[arm])
                    initial = rooted_model.begin(p, case.state)
                    parts = [jax.tree.map(lambda x: x[i : i + BLOCK], case.days) for i in range(0, DAYS, BLOCK)]
                    common = jax.block_until_ready(jax.device_put((case.site, initial, params, parts[0], p, norm)))
                    for name, module in modules.items():
                        get(name + "-forward", block(module), *common)
                        get(name + "-trace", block(module, trace=True), *common)

                    def forward(name, *, trace=False):
                        state = initial
                        pieces, timings = [], []
                        exe = executables[name + ("-trace" if trace else "-forward")]
                        for part in parts:
                            (state, daily), timing = call(exe, case.site, state, params, part, p, norm)
                            pieces.append(jax.device_get(daily))
                            timings.append(timing)
                        values = jax.tree.map(lambda *x: np.concatenate(x, axis=0), *pieces)
                        return (jax.device_get(state), values), {
                            k: sum(t[k] for t in timings) for k in ("cpu_s", "wall_s")
                        }

                    # One synchronized warm-up per variant, then alternating pairs.
                    for name in modules:
                        forward(name)
                    samples, first = {k: [] for k in modules}, {}
                    comparisons = []
                    for repeat in range(args.repeats):
                        order = list(modules) if repeat % 2 == 0 else list(reversed(modules))
                        current = {}
                        for name in order:
                            current[name], tm = forward(name)
                            samples[name].append(tm)
                            if name in first:
                                jax.tree.map(np.testing.assert_array_equal, first[name], current[name])
                            else:
                                first[name] = current[name]
                        fields = {name: package.flatten(x[1]) for name, x in current.items()}
                        states = {name: package.flatten(dict(state=x[0])) for name, x in current.items()}
                        comparisons.append(
                            dict(
                                daily=compare_fields(fields["original"], fields["packed"]),
                                final=compare_fields(states["original"], states["packed"]),
                            )
                        )
                    original, candidate = first["original"], first["packed"]
                    old_fields, new_fields = package.flatten(original[1]), package.flatten(candidate[1])
                    old_final = package.flatten(dict(state=original[0]))
                    new_final = package.flatten(dict(state=candidate[0]))
                    result.update(
                        samples=samples,
                        medians=summarize_samples(samples),
                        comparisons=comparisons,
                        audit_original=daily_run.audit(old_fields, initial, original[0]),
                        audit_packed=daily_run.audit(new_fields, initial, candidate[0]),
                    )
                    saved = forecast["sites"][site]["arms"][arm]
                    verify(saved["status"] == "ok", "shared forecast unavailable")
                    expected = package.read_npz(args.forecast / site / f"{arm}.npz", saved["daily"])
                    result["shared_alignment"] = compare_fields(expected, old_fields)

                    trace_old, trace_old_time = forward("original", trace=True)
                    trace_new, trace_new_time = forward("packed", trace=True)
                    old_d, old_p, old_c = trace_old[1]
                    new_d, new_p, new_c = trace_new[1]
                    result["trace"] = compare_fields(
                        package.flatten(dict(daily=old_d, prediction=old_p, canopy=old_c)),
                        package.flatten(dict(daily=new_d, prediction=new_p, canopy=new_c)),
                    )
                    gates_old = masks(old_d, old_p, old_c, initial, case.days)
                    gates_new = masks(new_d, new_p, new_c, initial, case.days)
                    result.update(
                        gates=compare_masks(gates_old, gates_new),
                        trace_timing=dict(original=trace_old_time, packed=trace_new_time),
                    )

                    weather = rooted_model.encode(p, norm, parts[0])
                    jac_args = jax.block_until_ready(jax.device_put((q, case.site, initial, params, weather, p, norm)))
                    jac_results, jac_times = {}, {}
                    for name, module in modules.items():
                        exe = get(name + "-matrix", jacobian_function(module), *jac_args)
                        jac_results[name], jac_times[name] = call(exe, *jac_args)
                    (old_y, old_j), (new_y, new_j) = jac_results["original"], jac_results["packed"]
                    result["matrix"] = compare_matrix(old_j, new_j)
                    result["matrix"]["observation_max_abs"] = float(
                        np.max(np.abs(np.asarray(old_y) - np.asarray(new_y)))
                    )
                    result["matrix_timing"] = jac_times
                    dest = args.output / site / arm
                    dest.mkdir(parents=True)
                    result["archives"] = {
                        "original_daily": package.save_npz(dest / "original_daily.npz", old_fields),
                        "packed_daily": package.save_npz(dest / "packed_daily.npz", new_fields),
                        "original_final": package.save_npz(dest / "original_final.npz", old_final),
                        "packed_final": package.save_npz(dest / "packed_final.npz", new_final),
                        "gates": package.save_npz(
                            dest / "gates.npz",
                            {
                                **{"original." + k: v for k, v in gates_old.items()},
                                **{"packed." + k: v for k, v in gates_new.items()},
                            },
                        ),
                        "matrix": package.save_npz(
                            dest / "matrix.npz",
                            dict(
                                original=np.asarray(old_j),
                                packed=np.asarray(new_j),
                                original_observation=np.asarray(old_y),
                                packed_observation=np.asarray(new_y),
                            ),
                        ),
                    }
                    failures = (
                        sum(x["daily"]["failures"] + x["final"]["failures"] for x in comparisons)
                        + result["shared_alignment"]["failures"]
                        + result["trace"]["failures"]
                        + sum(x["changes"] for x in result["gates"].values())
                        + result["matrix"]["failures"]
                    )
                    result["status"] = "ok" if failures == 0 else "mismatch"
                    result["failure_count"] = failures
                except Exception as exc:
                    result.update(status="failed", reason=f"{type(exc).__name__}: {exc}")
                save()
                print(site, arm, result["status"], result.get("reason", ""), flush=True)
            entry["status"] = "ok" if all(entry["arms"][name]["status"] == "ok" for name in ARM_NAMES) else "partial"
        except Exception as exc:
            entry.update(status="failed", reason=f"{type(exc).__name__}: {exc}")
        save()
    verify(record["source"] == scripts(SOURCES), "source changed")
    record["complete"] = True
    save()
    write(args.output / "complete.json", dict(run=sha((args.output / "run.json").read_bytes())))
    return record


def options():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "cache", "panel", "fit", "forecast", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--prefix", type=int, default=8)
    parser.add_argument("--sites", nargs="+", required=True)
    parser.add_argument("--step", type=int)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--cpu", type=int, default=16)
    parser.add_argument(
        "--training", action="store_true", help="compare one 3-year training gradient without updating weights"
    )
    return parser.parse_args()


if __name__ == "__main__":
    parsed = options()
    training_run(parsed) if parsed.training else run(parsed)
