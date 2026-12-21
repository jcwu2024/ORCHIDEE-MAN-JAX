"""Three-factor teacher substitution in the signed rooted training recurrence."""

import argparse
import hashlib
import os
from pathlib import Path
from time import perf_counter, process_time

import numpy as np

from . import batch_fit, scale_base_fit, shared_data, shared_score, training_catalog, training_replay
from . import compact_package as package
from .compact_run import OBS, compile_checked, execute
from .delivery_capture import sha, verify
from .fit_horizon import write
from .fit_water import identity, scripts
from .memory_inputs import runtime

FACTORS = ("W", "Q", "T")
ARMS = training_catalog.ARMS
SITES = ("021", "189", "313", "193", "273", "331", "009", "115")
SEEDS = (43, 71)
ATOL = 1e-8
ALL = 7
CONDUCTANCE_DIAGNOSTICS = ("gsmean", "gs_sum")
PLAN = Path(__file__).with_name("BRIDGE_PROTOCOL.md")
SOURCES = tuple(
    dict.fromkeys(batch_fit.SOURCES + ("architecture_model", "signed_rooted", "root_replay", "bridge_swap"))
)


def mask(bits):
    verify(0 <= bits <= ALL, "factor mask")
    return np.asarray([bool(bits & (1 << i)) for i in range(len(FACTORS))])


def substitute(pred, truth, entering, selected):
    """Select HYDROL profile and replay roots, then select surface humidity and soil temperature."""
    import jax
    import jax.numpy as jnp

    from . import root_replay

    y = pred.end
    roots, h, g = jax.lax.cond(
        selected[0],
        lambda: root_replay.day(entering, truth.shumdiag),
        lambda: (pred.roots, y.humrel, y.growth),
    )
    fields = y._replace(
        humrel=h,
        qsurf=jnp.where(selected[1], truth.qsurf, y.qsurf),
        growth=g,
        stempdiag=jnp.where(selected[2], truth.stempdiag, y.stempdiag),
        shumdiag=jnp.where(selected[0], truth.shumdiag, y.shumdiag),
    )
    return roots, fields


def integrate(site, column, params, days, p, norm, teacher, selected):
    """Run one continuous six-year trajectory, with no resets beyond the source annual firstcall."""
    import jax
    import jax.numpy as jnp
    from jax.experimental import checkify

    from . import architecture_model, daily_boundary, root_replay, signed_rooted

    model = signed_rooted.model
    encoded = model.encode(p, norm, days)
    if params.shape != (4,) or encoded.end_clock.ndim != 1 or not encoded.end_clock.size:
        raise ValueError("expected four parameters and a nonempty trajectory")
    checkify.check(
        jnp.all(site.heat.njsc == 2)
        & (site.initial_roots[0] == 0.0)
        & jnp.all(site.initial_roots >= 0.0)
        & (jnp.abs(site.initial_roots.sum() - 1.0) < 1e-10),
        "requires verified USDA2 root configuration",
    )

    def step(old, inputs):
        day, truth = inputs
        # The unmodified dawn routine verifies the live decoder, including root support,
        # even when one or more of its outputs will be physically substituted.
        state, memory, pred, _, _, _ = signed_rooted.forcing_at_dawn(site, old, day, p, norm)
        entering = jnp.where(day.new_year, site.initial_roots, state.roots)
        roots, y = substitute(pred, truth, entering, selected)
        checkify.check(
            jnp.all(jnp.isfinite(y.qsurf))
            & jnp.all(y.qsurf >= 0.0)
            & jnp.all(jnp.isfinite(y.humrel))
            & jnp.all(jnp.isfinite(y.growth))
            & jnp.all(jnp.isfinite(y.shumdiag))
            & jnp.all(jnp.isfinite(y.stempdiag))
            & jnp.all(roots >= 0)
            & (jnp.abs(roots.sum() - 1.0) < 1e-10)
            & jnp.all((entering != 0.0) | (roots == 0.0)),
            "invalid substituted profile or roots at {clock}",
            clock=day.end_clock,
        )
        fields = daily_boundary.inlet(y, state.humrel, state.qsurf)
        plant, daily, canopy = architecture_model.signed_living(site, state, params, day, fields)
        new = model.State(plant, memory, y.humrel[-1], y.qsurf[-1], state.inundation, day.end_clock, roots)
        ending_stress = jnp.clip(y.shumdiag[-1] / root_replay.PCENT, 0.0, 1.0).at[0].set(0.0)
        return new, (
            daily,
            fields,
            y.humrel[-1],
            y.qsurf[-1],
            roots,
            roots * ending_stress,
            state.plant,
            plant.carbon,
            canopy,
        )

    return jax.lax.scan(step, model.begin(p, column), (encoded, teacher))


def independent(site, column, params, days, p, norm):
    """Existing label-free signed prediction, independently compiled for the zero replacement control."""
    from .training_probe import forward

    return forward(p, norm, site, column, params, days, block=0)


def digest_array(x):
    x = np.ascontiguousarray(x)
    h = hashlib.sha256()
    h.update(str(x.dtype).encode())
    h.update(repr(x.shape).encode())
    h.update(memoryview(x).cast("B"))
    return h.hexdigest()


def compare(x, y, *, relative=False):
    a, b = np.asarray(x), np.asarray(y)
    verify(a.shape == b.shape, f"control shape {a.shape} != {b.shape}")
    verify(np.isfinite(a).all() and np.isfinite(b).all(), "control nonfinite")
    delta = np.abs(a.astype(np.float64) - b.astype(np.float64))
    discrete = a.dtype.kind in "biu"
    mismatch = a != b if discrete else delta > ATOL
    first = list(map(int, np.unravel_index(int(np.argmax(mismatch)), mismatch.shape))) if mismatch.any() else None
    report = dict(
        count=int(a.size),
        exact=int((a == b).sum()),
        mismatch=int(mismatch.sum()),
        max_abs=float(delta.max(initial=0)),
        first_mismatch=first,
        reference_sha=digest_array(a),
        actual_sha=digest_array(b),
    )
    if relative:
        norm = np.linalg.norm(a.ravel())
        report["relative_l2"] = float(np.linalg.norm(delta.ravel()) / norm) if norm else None
    return report


def check_controls(baseline, terminal, daily, truth, out, fields, days):
    """Compare zero-mask ordinary forecast and full-mask physical labels separately."""
    if baseline is not None:
        obs, end = baseline
        a, b = package.flatten(dict(end=end)), package.flatten(dict(end=terminal))
        verify(set(a) == set(b), "ordinary terminal schema")
        return {"obs": compare(obs, daily["obs"]), **{k: compare(a[k], b[k]) for k in a}}

    _, _, h, q, roots, us, plant, carbon, canopy = out
    # The archive h/q are step-entry; the supplied fields have been shifted back
    # by daily_boundary.inlet. Other boundaries are step-end.
    pairs = {k: (truth[k], daily[k]) for k in ("obs", "clock", "inundation")}
    pairs.update({k: (truth[k], daily[k]) for k in daily if k.startswith("carbon.")})
    pairs.update({k: (truth[k], getattr(fields, k)) for k in fields._fields})
    pairs.update(
        {
            "next_humrel": (truth["next_humrel"], h),
            "next_qsurf": (truth["next_qsurf"], q),
            "roots": (truth["roots"], roots),
            "us": (truth["us"], us),
            "active": (truth["active"], canopy.assimilate),
            "gpp": (truth["gpp"], canopy.gpp),
            "gsmean": (truth["gsmean"], canopy.gsmean),
            "carbon": (truth["carbon"], carbon),
        }
    )
    pairs.update({k: (truth[k], getattr(plant, k)) for k in ("lai", "vcmax", "veget", "temp_growth")})
    pairs.update(
        {
            "active_daily": (truth["active"].sum(axis=1), daily["active"]),
            "supplied": (
                ((truth["humrel"] > 1e-8) & (np.asarray(days.air.swdown) > 1e-8)).sum(axis=1),
                daily["supplied"],
            ),
            "h_mean": (truth["humrel"].mean(axis=1), daily["h_mean"]),
            "gs_sum": (truth["gsmean"].sum(axis=1), daily["gs_sum"]),
            "min_q": (truth["qsurf"].min(axis=1), daily["min_q"]),
            "min_soil": (truth["stempdiag"].min(axis=(1, 2)), daily["min_soil"]),
            "root_support": (truth["roots"] != 0, roots != 0),
            "uptake_support": (truth["us"] != 0, us != 0),
            "humrel_zero": (truth["humrel"] == 0, fields.humrel == 0),
            "humrel_gate": (truth["humrel"] > 1e-8, fields.humrel > 1e-8),
            "growth_zero": (truth["growth"] == 0, fields.growth == 0),
            "gpp_zero": (truth["obs"][:, 0] == 0, daily["obs"][:, 0] == 0),
            "gs_zero": (truth["gsmean"] == 0, canopy.gsmean == 0),
        }
    )
    return {k: compare(a, b, relative=k in CONDUCTANCE_DIAGNOSTICS) for k, (a, b) in pairs.items()}


def error_channels(physical, forecast):
    """Original shared_score plus summed autotrophic respiration, scaled on its physical base RMS."""
    score = shared_score.score(physical, forecast)
    refs = {k: shared_score.periods(v) for k, v in physical.items()}
    preds = {k: shared_score.periods(v) for k, v in forecast.items()}
    ref = {k: v[4] + v[5] for k, v in refs.items()}
    pred = {k: v[4] + v[5] for k, v in preds.items()}
    scale = max(shared_score.rms(ref["base"]), sum(shared_score.FLOOR[4:]))
    residual = {k: pred[k] - ref[k] for k in ref}
    result = {"A": score["A"], "D": score["D"]}
    for k, table in (("A", score["trajectory"]), ("D", score["response"])):
        result.update({f"{k}.{name}": float(np.mean([v[name] for v in table.values()])) for name in OBS})
    result["A.Ra"] = float(np.mean([shared_score.rms(x) / scale for x in residual.values()]))
    result["D.Ra"] = float(
        np.mean([shared_score.rms(x - residual["base"]) / scale for k, x in residual.items() if k != "base"])
    )
    return dict(metrics=result, shared=score, Ra_scale=float(scale))


def factorial(errors):
    """Exact Shapley and interaction dividends for eight complete subset errors."""
    verify(set(errors) == set(range(ALL + 1)) and np.isfinite(list(errors.values())).all(), "complete factorial")
    values = {s: float(errors[0] - errors[s]) for s in range(ALL + 1)}
    dividends = {0: 0.0}
    for s in range(1, ALL + 1):
        dividends[s] = values[s] - sum(dividends[t] for t in range(s) if (t & s) == t)
    shapley = {
        factor: sum(v / s.bit_count() for s, v in dividends.items() if s & (1 << i)) for i, factor in enumerate(FACTORS)
    }
    verify(np.isclose(sum(shapley.values()), values[ALL], rtol=1e-11, atol=1e-10), "Shapley efficiency")
    return dict(
        errors=errors,
        reduction=values[ALL],
        shapley=shapley,
        singletons={k: values[1 << i] for i, k in enumerate(FACTORS)},
        interactions={
            "+".join(k for i, k in enumerate(FACTORS) if s & (1 << i)): v
            for s, v in dividends.items()
            if s.bit_count() > 1
        },
    )


def evaluate_site(args, dataset, site, p, norm, proc, cache):
    import jax

    from . import daily_fit, daily_run, rooted_model

    case = dataset.case(site, 6)
    _, _, labels, row = dataset.paths[(site, 6)]
    physical = {}
    forecasts = {bits: {} for bits in range(ALL + 1)}
    archived = {"clock": np.asarray(case.days.end_clock)}
    results = {bits: {} for bits in forecasts}
    for name in ARMS:
        params, z = shared_data.reference(labels, row, case, name)
        verify(
            z["obs"].shape == (2190, 6) and z["carbon.valid"].all() and np.abs(z["carbon.balance"]).max() < ATOL,
            "invalid physical target",
        )
        for k in ("humrel", "qsurf"):
            np.testing.assert_array_equal(z[k][0, 0], getattr(case.state.fast, k))
            np.testing.assert_array_equal(z[k][1:, 0], z["next_" + k][:-1])
        truth = daily_fit.sample(case.site, case.state, case.days, z).target
        physical[name] = archived[f"physical.{name}.obs"] = z["obs"]
        init = jax.device_get(rooted_model.begin(p, case.state))
        args_base = jax.block_until_ready(jax.device_put((case.site, case.state, params, case.days, p, norm)))
        args_swap = args_base + (jax.device_put(truth),)
        comps = [(("baseline",), independent, args_base), (("swap",), integrate, args_swap + (mask(0),))]
        for prefix, fn, values in comps:
            leaves, spec = jax.tree.flatten(values)
            key = prefix + (spec, tuple((x.shape, x.dtype, getattr(x, "weak_type", False)) for x in leaves))
            if key not in cache:
                cache[key], build = compile_checked(fn, *values)
                print("compiled", prefix, build, flush=True)
                yield_build = dict(build=build, type=prefix[0])
            else:
                yield_build = None
            if prefix[0] == "baseline":
                baseline_exe = cache[key]
                baseline_build = yield_build
            else:
                swap_exe = cache[key]
                swap_build = yield_build

        baseline, timing_baseline = execute(baseline_exe, *args_base)
        baseline = jax.device_get(baseline)
        archived[f"baseline.{name}.obs"] = baseline[0]
        archived.update({f"baseline.{name}.{k}": v for k, v in package.flatten(dict(end=baseline[1])).items()})
        for bits in forecasts:
            try:
                (end, out), timing = execute(swap_exe, *args_swap, mask(bits))
                end, out = jax.device_get((end, out))
                daily = package.flatten(out[0])
                checks = daily_run.audit(daily, init, end)
                control = None
                if bits == 0 or bits == ALL:
                    control = check_controls(baseline if bits == 0 else None, end, daily, z, out, out[1], case.days)
                result = dict(status="ok", timing=timing, checks=checks, control=control)
                if bits == 0:
                    result.update(baseline_timing=timing_baseline, baseline_build=baseline_build, swap_build=swap_build)
                result["failed_fields"] = [k for k, r in (control or {}).items() if r["mismatch"]]
                # In signed_living, C3 feeds x.gpp to carbon forcing. The raw
                # conductance only reaches the returned Record.gs_sum, never State.
                # Keep its own absolute check and relative L2 error separately.
                result["diagnostic_failures"] = [k for k in result["failed_fields"] if k in CONDUCTANCE_DIAGNOSTICS]
                result["gate"] = not (set(result["failed_fields"]) - set(CONDUCTANCE_DIAGNOSTICS))
                forecasts[bits][name] = archived[f"{bits}.{name}.obs"] = daily["obs"]
                archived.update({f"{bits}.{name}.{k}": v for k, v in package.flatten(dict(end=end)).items()})
                del end, out, daily
            except Exception as exc:
                result = dict(status="failed", reason=f"{type(exc).__name__}: {exc}", gate=False)
            results[bits][name] = result
        print(
            site,
            name,
            "masks",
            sum(results[b][name]["status"] == "ok" for b in forecasts),
            "gate failures",
            {
                b: r[name].get("failed_fields") or r[name].get("reason")
                for b, r in results.items()
                if not r[name]["gate"]
            },
            "peak MiB",
            proc.memory_info().peak_wset / 2**20,
            flush=True,
        )
        verify(proc.memory_info().peak_wset < 3 * 2**30, "3 GiB ceiling")
        del z, truth, args_swap, args_base, baseline
    complete = all(set(v) == set(ARMS) for v in forecasts.values())
    gated = complete and all(r["gate"] for v in results.values() for r in v.values())
    scores = {bits: error_channels(physical, pred) for bits, pred in forecasts.items() if set(pred) == set(ARMS)}
    attribution = (
        {k: factorial({bits: v["metrics"][k] for bits, v in scores.items()}) for k in scores[0]["metrics"]}
        if gated
        else None
    )
    array_sha = {k: digest_array(v) for k, v in archived.items()}
    path = args.output / f"{site}.npz"
    digest = package.save_npz(path, archived)
    verify(sha(path.read_bytes()) == digest, "archived array packet")
    return dict(
        status="ok" if gated else "incomplete",
        source=row,
        complete=complete,
        gated=gated,
        masks=results,
        scores=scores,
        attribution=attribution,
        npz_sha=digest,
        array_sha=array_sha,
    )


def run(args):
    start, cpu = perf_counter(), process_time()
    proc, ident = runtime(args)
    verify(
        args.cpu in {43: (10,), 71: (12, 14)}[args.seed]
        and all(os.getenv(k) == v for k, v in training_replay.ENV.items()),
        "CPU, thread or precision",
    )
    ids = identity(args)
    verify(
        ids["physics"] == training_replay.PHYSICS
        and Path(ids["module"]).resolve() == Path("jax_orchidee/__init__.py").resolve(),
        "checkout",
    )
    protocol = sha(PLAN.read_bytes())
    specs, _, inputs = scale_base_fit.definition(args.root, "expanded", "extended")
    dataset = training_catalog.TrainingWindows("expanded", inputs, ident, cache_size=1)
    sites = [next(s for s in dataset.rows if s.startswith(k + ".")) for k in SITES]
    verify(set(sites) == {k for k, v in specs["contract"]["years"].items() if v == 24}, "long training roster")
    folder = args.root / batch_fit.BASE / "fit" / "extended" / "expanded" / "m48" / str(args.seed)
    record = batch_fit.verify_fit(args.root, folder)
    p, norm, _ = batch_fit.parents.restore(folder, record, record["completed"])
    verify(
        record["network"] == dict(seed=args.seed, width=24, memory=48) and record["runtime"] == ident,
        "checkpoint identity or runtime",
    )
    report = dict(
        **ids,
        runtime=ident,
        source=scripts(SOURCES),
        protocol=protocol,
        seed=args.seed,
        weights=record["checkpoints"][str(record["completed"])]["sha"],
        checkpoint_report=sha((folder / "run.json").read_bytes()),
        fit=str(folder),
        catalog=dataset.evidence,
        sites={},
        site_order=sites,
        arms=ARMS,
        factors=FACTORS,
    )
    args.output.mkdir(parents=True, exist_ok=False)
    cache = {}
    for s in sites:
        report["sites"][s] = evaluate_site(args, dataset, s, p, norm, proc, cache)
        report.update(
            wall_s=perf_counter() - start, cpu_s=process_time() - cpu, peak_mib=proc.memory_info().peak_wset / 2**20
        )
        write(args.output / "run.json", report)
        print(s, report["sites"][s]["status"], report["cpu_s"], flush=True)
    verify(report["source"] == scripts(SOURCES) and protocol == sha(PLAN.read_bytes()), "changed source")
    write(args.output / "complete.json", {"run": sha((args.output / "run.json").read_bytes()), "sites": len(sites)})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "cache", "output"):
        parser.add_argument("--" + k, type=Path, required=True)
    parser.add_argument("--seed", type=int, choices=SEEDS, required=True)
    parser.add_argument("--cpu", type=int, choices=(10, 12, 14), required=True)
    run(parser.parse_args())
