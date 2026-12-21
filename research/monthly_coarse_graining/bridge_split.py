"""Training-only split of B4 soil-water substitutions into wet gates and positive amounts."""

import argparse
import json
import os
from pathlib import Path
from time import perf_counter, process_time

import numpy as np

from . import batch_fit, bridge_swap_summary, scale_base_fit, shared_data, training_catalog, training_replay
from . import bridge_swap as b
from . import compact_package as package
from .compact_run import compile_checked, execute
from .delivery_capture import sha, verify
from .fit_horizon import write
from .fit_water import identity, scripts
from .memory_inputs import runtime

FACTORS = ("G", "P", "Q")
MASKS = ("0", "G", "P", "GP", "Q", "GQ", "PQ", "GPQ")
OVERLAP = {0: 0, 3: 1, 4: 2, 7: 3}
CPUS = {43: 2, 71: 4}
PLAN = Path(__file__).with_name("BRIDGE_SPLIT_PROTOCOL.md")
SOURCES = b.SOURCES + ("bridge_swap_summary", "bridge_split", "bridge_split_summary")


def substitute(pred, truth, entering, selected):
    """Use the physical positive amount only where the physical gate is wet."""
    import jax
    import jax.numpy as jnp

    from . import root_replay

    y = pred.end
    physical_wet = truth.shumdiag > 0.0
    wet = jnp.where(selected[0], physical_wet, pred.wet > 0.0)
    amount = jnp.where(selected[1] & physical_wet, truth.shumdiag, pred.amount)
    profile = jnp.where(wet, amount, 0.0)
    replace = selected[0] | selected[1]
    roots, h, g = jax.lax.cond(
        replace,
        lambda: root_replay.day(entering, profile),
        lambda: (pred.roots, y.humrel, y.growth),
    )
    fields = y._replace(
        humrel=h,
        qsurf=jnp.where(selected[2], truth.qsurf, y.qsurf),
        growth=g,
        shumdiag=jnp.where(replace, profile, y.shumdiag),
    )
    return roots, fields


def integrate(site, column, params, days, p, norm, teacher, selected):
    """Replicate B4's checked live scan, with its profile selector split into G and P."""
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
        stress = jnp.clip(y.shumdiag[-1] / root_replay.PCENT, 0.0, 1.0).at[0].set(0.0)
        return new, (daily, fields, y.humrel[-1], y.qsurf[-1], roots, roots * stress, state.plant, plant.carbon, canopy)

    return jax.lax.scan(step, model.begin(p, column), (encoded, teacher))


def factorial(errors):
    """Reuse B4's exact allocation and add two-factor marginal changes conditional on Q."""
    result = b.factorial(errors)
    rename = dict(zip(b.FACTORS, FACTORS, strict=True))
    for key in ("singletons", "shapley", "interactions"):
        result[key] = {"+".join(rename[k] for k in name.split("+")): val for name, val in result[key].items()}
    for q in (0, 4):
        result[f"Q{int(bool(q))}"] = {
            "G": ((errors[q] - errors[q + 1]) + (errors[q + 2] - errors[q + 3])) / 2,
            "P": ((errors[q] - errors[q + 2]) + (errors[q + 1] - errors[q + 3])) / 2,
            "GP": errors[q] - errors[q + 3],
        }
        margin = result[f"Q{int(bool(q))}"]
        verify(np.isclose(margin["G"] + margin["P"], margin["GP"], rtol=1e-11, atol=1e-10), "conditional efficiency")
    return result


def process_rows(truth, fields, roots, swdown):
    """Sufficient statistics by day; step-entry humrel, step-end growth and roots."""
    lit = np.asarray(swdown) > 1e-8
    h0, h = truth["humrel"], fields.humrel
    return np.column_stack(
        (
            (lit & ((h0 > 1e-8) != (h > 1e-8))).sum(axis=1),
            lit.sum(axis=1),
            np.where(lit, np.abs(h0 - h), 0.0).sum(axis=1),
            np.abs(truth["growth"] - fields.growth).sum(axis=1),
            (roots != 0.0).sum(axis=1),
            (truth["roots"] != 0.0).sum(axis=1),
        )
    )


def process_summary(rows):
    verify(rows.shape == (2190, 6) and np.isfinite(rows).all() and (rows >= 0).all(), "process measures")
    gate, light, humidity, growth, _, _ = rows.sum(axis=0)
    verify(0 < light <= 48 * len(rows) and gate <= light, "daylight denominators")
    return dict(
        daylight_steps=int(light),
        gate_mismatch=int(gate),
        light_gate_error=float(gate / light),
        light_humrel_mae=float(humidity / light),
        growth_mae=float(growth / (48 * len(rows))),
        root_layers=rows[364::365, 4].astype(int).tolist(),
        reference_root_layers=rows[364::365, 5].astype(int).tolist(),
    )


def load_b4(folder, seed):
    old_source = dict(scripts(b.SOURCES), bridge_swap=sha((folder / "bridge_swap_executed.py").read_bytes()))
    path, run = bridge_swap_summary.sealed(folder, seed, old_source)
    verify(run["seed"] == seed and run["arms"] == list(b.ARMS) and run["factors"] == list(b.FACTORS), "scope")
    verify([s.split(".")[0] for s in run["site_order"]] == list(b.SITES), "site order")
    verify(set(run["site_order"]) == set(run["sites"]), "B4 site coverage")
    return run, sha((path / "run.json").read_bytes())


def b4_site(folder, seed, b4, site):
    record = b4["sites"][site]
    verify(record["gated"], "B4 reference site must pass its original controls")
    return bridge_swap_summary.arrays_checked(folder / f"seed{seed}", site, record)


def overlap_control(reference, arm, bits, obs, end):
    prefix = f"{OVERLAP[bits]}.{arm}."
    fields = {k.removeprefix(prefix): v for k, v in reference.items() if k.startswith(prefix)}
    actual = {"obs": obs, **end}
    verify(set(actual) == set(fields), "B4 corner schema")
    return {k: b.compare(fields[k], v) for k, v in actual.items()}


def evaluate_site(args, dataset, site, p, norm, proc, cache, reference_run):
    import jax

    from . import daily_fit, daily_run, rooted_model

    case = dataset.case(site, 6)
    _, _, labels, row = dataset.paths[(site, 6)]
    verify(json.loads(json.dumps(row)) == reference_run["sites"][site]["source"], "B4 label identity")
    reference = b4_site(args.b4, args.seed, reference_run, site)
    physical = {}
    forecasts = {bits: {} for bits in range(8)}
    archived = {"clock": np.asarray(case.days.end_clock)}
    np.testing.assert_array_equal(reference["clock"], archived["clock"])
    results = {bits: {} for bits in forecasts}
    for arm in b.ARMS:
        params, z = shared_data.reference(labels, row, case, arm)
        verify(
            z["obs"].shape == (2190, 6) and z["carbon.valid"].all() and np.abs(z["carbon.balance"]).max() < b.ATOL,
            "invalid physical target",
        )
        for k in ("humrel", "qsurf"):
            np.testing.assert_array_equal(z[k][0, 0], getattr(case.state.fast, k))
            np.testing.assert_array_equal(z[k][1:, 0], z["next_" + k][:-1])
        truth = daily_fit.sample(case.site, case.state, case.days, z).target
        verify(np.isfinite(truth.shumdiag).all() and (truth.shumdiag >= 0.0).all(), "physical profile gate domain")
        physical[arm] = archived[f"physical.{arm}.obs"] = z["obs"]
        np.testing.assert_array_equal(z["obs"], reference[f"physical.{arm}.obs"])
        init = jax.device_get(rooted_model.begin(p, case.state))
        values = jax.block_until_ready(jax.device_put((case.site, case.state, params, case.days, p, norm, truth)))
        leaves, spec = jax.tree.flatten(values)
        key = (spec, tuple((x.shape, x.dtype, getattr(x, "weak_type", False)) for x in leaves))
        if key not in cache:
            cache[key], build = compile_checked(integrate, *values, b.mask(0))
            print("compiled", build, flush=True)
        else:
            build = None
        for bits in forecasts:
            try:
                (end, out), timing = execute(cache[key], *values, b.mask(bits))
                end, out = jax.device_get((end, out))
                daily = package.flatten(out[0])
                checks = daily_run.audit(daily, init, end)
                end_fields = package.flatten(dict(end=end))
                obs = daily["obs"]
                control = overlap_control(reference, arm, bits, obs, end_fields) if bits in OVERLAP else None
                rows = process_rows(z, out[1], out[4], case.days.air.swdown)
                process = process_summary(rows)
                failed = [k for k, proof in (control or {}).items() if proof["mismatch"]]
                result = dict(
                    status="ok",
                    timing=timing,
                    checks=checks,
                    control=control,
                    gate=not failed,
                    failed_fields=failed,
                    process=process,
                )
                if bits == 0:
                    result["build"] = build
                forecasts[bits][arm] = archived[f"{bits}.{arm}.obs"] = obs
                archived.update({f"{bits}.{arm}.{k}": v for k, v in end_fields.items()})
                archived[f"{bits}.{arm}.process"] = rows
                del end, out, daily, end_fields, obs, rows
            except Exception as exc:
                result = dict(status="failed", reason=f"{type(exc).__name__}: {exc}", gate=False)
            results[bits][arm] = result
            verify(proc.memory_info().peak_wset < 3 * 2**30, "3 GiB ceiling")
        print(
            site,
            arm,
            "masks",
            sum(results[i][arm]["status"] == "ok" for i in forecasts),
            "gate failures",
            {i: g[arm].get("failed_fields") or g[arm].get("reason") for i, g in results.items() if not g[arm]["gate"]},
            "peak MiB",
            proc.memory_info().peak_wset / 2**20,
            flush=True,
        )
        del z, truth, values
    complete = all(set(v) == set(b.ARMS) for v in forecasts.values())
    gated = complete and all(r["gate"] for v in results.values() for r in v.values())
    scores = {bits: b.error_channels(physical, pred) for bits, pred in forecasts.items() if set(pred) == set(b.ARMS)}
    attribution = (
        {k: factorial({bits: v["metrics"][k] for bits, v in scores.items()}) for k in scores[0]["metrics"]}
        if gated
        else None
    )
    path = args.output / f"{site}.npz"
    digest = package.save_npz(path, archived)
    verify(sha(path.read_bytes()) == digest, "archived packet")
    return dict(
        status="ok" if gated else "incomplete",
        source=row,
        complete=complete,
        gated=gated,
        masks=results,
        scores=scores,
        attribution=attribution,
        npz_sha=digest,
        b4_npz_sha=reference_run["sites"][site]["npz_sha"],
        array_sha={k: b.digest_array(v) for k, v in archived.items()},
    )


def run(args):
    start, cpu = perf_counter(), process_time()
    proc, ident = runtime(args)
    verify(
        args.cpu == CPUS[args.seed] and all(os.getenv(k) == v for k, v in training_replay.ENV.items()),
        "CPU, threads or precision",
    )
    ids = identity(args)
    verify(
        ids["physics"] == training_replay.PHYSICS
        and Path(ids["module"]).resolve() == Path("jax_orchidee/__init__.py").resolve(),
        "checkout",
    )
    protocol = sha(PLAN.read_bytes())
    original, b4_run_sha = load_b4(args.b4, args.seed)
    specs, _, inputs = scale_base_fit.definition(args.root, "expanded", "extended")
    dataset = training_catalog.TrainingWindows("expanded", inputs, ident, cache_size=1)
    sites = [next(s for s in dataset.rows if s.startswith(k + ".")) for k in b.SITES]
    verify(set(sites) == {k for k, v in specs["contract"]["years"].items() if v == 24}, "long training roster")
    verify(
        sites == original["site_order"] and json.loads(json.dumps(dataset.evidence)) == original["catalog"],
        "B4 catalog",
    )
    folder = args.root / batch_fit.BASE / "fit" / "extended" / "expanded" / "m48" / str(args.seed)
    record = batch_fit.verify_fit(args.root, folder)
    p, norm, _ = batch_fit.parents.restore(folder, record, record["completed"])
    checkpoint = sha((folder / "run.json").read_bytes())
    weights = record["checkpoints"][str(record["completed"])]["sha"]
    verify(
        record["network"] == dict(seed=args.seed, width=24, memory=48)
        and record["runtime"] == ident == original["runtime"],
        "checkpoint identity or runtime",
    )
    verify(weights == original["weights"] and checkpoint == original["checkpoint_report"], "B4 checkpoint")
    report = dict(
        **ids,
        runtime=ident,
        source=scripts(SOURCES),
        protocol=protocol,
        seed=args.seed,
        weights=weights,
        checkpoint_report=checkpoint,
        fit=str(folder),
        catalog=dataset.evidence,
        b4=str(args.b4.resolve()),
        b4_run=b4_run_sha,
        sites={},
        site_order=sites,
        arms=b.ARMS,
        factors=FACTORS,
        masks=MASKS,
        overlap=OVERLAP,
    )
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "bridge_split_executed.py").write_bytes(Path(__file__).read_bytes())
    cache = {}
    for site in sites:
        report["sites"][site] = evaluate_site(args, dataset, site, p, norm, proc, cache, original)
        report.update(
            wall_s=perf_counter() - start, cpu_s=process_time() - cpu, peak_mib=proc.memory_info().peak_wset / 2**20
        )
        write(args.output / "run.json", report)
        print(site, report["sites"][site]["status"], report["cpu_s"], flush=True)
    verify(report["source"] == scripts(SOURCES) and protocol == sha(PLAN.read_bytes()), "changed source")
    verify(b4_run_sha == sha((args.b4 / f"seed{args.seed}" / "run.json").read_bytes()), "changed B4 reference")
    write(args.output / "complete.json", {"run": sha((args.output / "run.json").read_bytes()), "sites": len(sites)})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "cache", "output", "b4"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--seed", type=int, choices=b.SEEDS, required=True)
    parser.add_argument("--cpu", type=int, choices=CPUS.values(), required=True)
    run(parser.parse_args())
