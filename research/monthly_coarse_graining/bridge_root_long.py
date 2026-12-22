"""B21b: same two root paths over 48 years. Interventions are diagnostic only."""

import argparse
import os
from functools import partial
from pathlib import Path
from time import perf_counter, process_time


def options():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "cache", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--cpu", type=int, required=True)
    parser.add_argument("--seed", type=int, required=True, choices=(43, 71))
    return parser.parse_args()


if __name__ == "__main__":
    import psutil

    cli = options()
    os.environ.update(
        PJRT_NPROC="1",
        JAX_ENABLE_X64="1",
        JAX_PLATFORMS="cpu",
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
    )
    psutil.Process().cpu_affinity([cli.cpu])

# ruff: noqa: E402
import numpy as np

from . import bridge_pair_assess as assess
from . import bridge_root_probe as probe
from . import compact_package as package
from . import window_long as long
from .compact_audit import read_json, sha
from .delivery_capture import verify
from .fit_horizon import write
from .fit_water import identity, scripts
from .memory_inputs import runtime

BASE = probe.BASE / "long"
PLAN = Path(__file__).with_name("BRIDGE_ROOT_LONG_PROTOCOL.md")
PLAN_SHA = "bed2ecd6679e7a05780eeed58426c7036612e3c7b63b0ff56c4210c3bbfff483"
SOURCES = tuple(dict.fromkeys((*long.SOURCES, *probe.SOURCES, "bridge_pair_assess", "bridge_root_long")))
MODES = probe.MODES
SEEDS = probe.SEEDS
BACKENDS = long.BACKENDS
BLOCK = 3 * 365
ORIGINAL = {
    43: "57cb7c10cdbeaf7e4352a96ce3ecf596b37a6e85a0011ad354b0d8db23154d6b",
    71: "d7f67207f7ab86726ad0984a7aa2b7fe93768d3a2b527629644b073c0883a616",
}


def block(site, initial, params, days, p, norm, lagged, use, *, signed):
    """Only the two entering vectors can change. Recompute the original half-hour operator."""
    import jax
    import jax.numpy as jnp
    from jax.experimental import checkify

    from . import architecture_model
    from . import rooted_model as model

    encoded = model.encode(p, norm, days)
    if (
        params.shape != (4,)
        or encoded.end_clock.shape != (BLOCK,)
        or lagged.shape != (BLOCK, 11)
        or use.shape != (2,)
        or use.dtype != jnp.bool_
    ):
        raise ValueError("B21b three-year block")
    checkify.check(
        jnp.all(site.heat.njsc == 2)
        & (site.initial_roots[0] == 0.0)
        & jnp.all(site.initial_roots >= 0.0)
        & (jnp.abs(site.initial_roots.sum() - 1) < 1.0e-10),
        "B21 USDA2",
    )

    def step(old, xs):
        day, truth = xs
        state = model.base.opening(site, old, day)
        net_roots, physical = probe.select(state.roots, truth, site.initial_roots, day.new_year, use)
        dawn = model.net.dawn(site, state.plant, state.inundation, day.new_year)
        memory, pred = model.decoder.decode(
            p, norm, state.memory, net_roots, state.humrel, dawn, day.code, day.air.qair
        )
        # The uptake performed inside decode is unused. Re-enter the same original
        # layer operator using its own input in all four conditions.
        roots, h, g, gate, profile = model.decoder.uptake(physical, pred.wet, pred.amount)
        y = pred.end._replace(humrel=h, growth=g, shumdiag=profile)
        checkify.check(
            jnp.all(jnp.isfinite(memory))
            & jnp.all(jnp.isfinite(y.qsurf))
            & jnp.all(y.qsurf >= 0)
            & jnp.all(jnp.isfinite(h))
            & jnp.all(jnp.isfinite(g))
            & jnp.all(jnp.isfinite(gate))
            & jnp.all(jnp.isfinite(pred.logit))
            & jnp.all(jnp.isfinite(y.stempdiag))
            & jnp.all(jnp.isfinite(profile))
            & jnp.all(roots >= 0)
            & (jnp.abs(roots.sum() - 1) < 1.0e-10)
            & jnp.all((physical != 0.0) | (roots == 0.0)),
            "invalid B21 profile or state at {clock}",
            clock=day.end_clock,
        )
        fields = model.net.inlet(y, state.humrel, state.qsurf)
        living = architecture_model.signed_living if signed else model.base.living
        plant, daily, exchange = living(site, state, params, day, fields)
        new = model.State(plant, memory, h[-1], y.qsurf[-1], state.inundation, day.end_clock, roots)
        return new, (daily, roots, fields.humrel, fields.qsurf, exchange.gpp, exchange.assimilate, net_roots, physical)

    return jax.lax.scan(step, initial, (encoded, lagged))


def compare_dict(old, new):
    """Keep the auxiliary sum of conductances separate from the forecast outputs, as in B4."""
    verify(set(old) == set(new) and old, "B21b differing fields")
    worst = gs = 0.0
    for name, a in old.items():
        x, y = np.asarray(a), np.asarray(new[name])
        verify(x.shape == y.shape and np.isfinite(x).all() and np.isfinite(y).all(), "B21b invalid arrays")
        if x.dtype.kind in "uib":
            np.testing.assert_array_equal(x, y)
        if name in ("roots", "column.roots", "obs", "carbon.gpp", "gpp"):
            np.testing.assert_array_equal(np.sign(x), np.sign(y))
        if name in ("humrel", "column.humrel"):
            np.testing.assert_array_equal(x > 1e-8, y > 1e-8)
        err = float(np.max(np.abs(x.astype(float) - y.astype(float)), initial=0))
        if name == "gs_sum":
            gs = err
        else:
            verify(err <= probe.ATOL, ("B21b control", name, err))
            worst = max(worst, err)
    return worst, gs


def full_control(original, record, backend, fields, final):
    doc = record["backends"][backend]
    verify(
        doc["status"] == "ok" and sha(original / backend / "attempt.json") == doc["attempt_receipt"],
        "B21b archived B10 forecast",
    )
    ref = package.read_npz(original / backend / "base.npz", doc["daily"])
    old = package.read_npz(original / backend / "base-end.npz", doc["final"])
    day, gs = compare_dict(ref, {k: v for k, v in fields.items() if k != "roots"})
    end, _ = compare_dict(old, final)
    return max(day, end), gs


def prefix_control(short, fields, h, q, gpp, active):
    n = probe.trace.DAYS
    return compare_dict(
        {k: short[k] for k in ("obs", "clock", "roots", "humrel", "qsurf", "gpp", "active")},
        dict(
            obs=fields["obs"][:n],
            clock=fields["clock"][:n],
            roots=fields["roots"][:n],
            humrel=h[:n],
            qsurf=q[:n],
            gpp=gpp[:n],
            active=active[:n],
        ),
    )[0]


def run_segments(compiler, case, p, norm, initial, lagged, mode, backend):
    import jax

    verify(mode in MODES and backend in BACKENDS and len(lagged) == long.DAYS, "B21b selections")
    state = initial
    chunks = []
    times = []
    for i in range(0, long.DAYS, BLOCK):
        days = long.interval(case.days, int(state.clock), i, BLOCK)
        f = partial(block, signed=backend == "signed")
        (state, values), timing = compiler.run(
            backend, f, case.site, state, case.params, days, p, norm, lagged[i : i + BLOCK], probe.flags(mode)
        )
        verify(int(state.clock) == int(days.end_clock[-1]), "B21b segmented clock")
        chunks.append(jax.device_get(values))
        times.append(timing)
    values = jax.tree.map(lambda *xs: np.concatenate(xs), *chunks)
    return jax.device_get(state), values, times


def verify_forecast(case, initial, output, lagged, mode, short, original, record, backend):
    end, (daily, roots, h, q, gpp, active, network, physical), times = output
    audit = probe.check_used(
        roots, lagged, np.asarray(case.site.initial_roots), np.asarray(case.days.new_year), mode, network, physical
    )
    verify(
        audit["year_openings"] == 48 and (mode not in ("both", "free") or audit["different_days"] == 0),
        "B21b carried root history",
    )
    fields = package.flatten(daily)
    fields["roots"] = roots
    final = package.flatten(dict(column=end))
    checks = probe.trace.daily_run.audit(fields, initial, end)
    np.testing.assert_array_equal(roots[-1], end.roots)
    np.testing.assert_array_equal(daily.clock, case.days.end_clock)
    np.testing.assert_allclose(gpp.sum(1), daily.obs[:, 0], atol=1e-12, rtol=1e-13)
    np.testing.assert_array_equal(active.sum(1), daily.active)
    np.testing.assert_array_equal(gpp[~active], 0.0)
    np.testing.assert_allclose(h.mean(1), daily.h_mean, atol=1e-12, rtol=0)
    np.testing.assert_allclose(q.min(1), daily.min_q, atol=1e-12, rtol=0)
    np.testing.assert_array_equal(((h > 1e-8) & (np.asarray(case.days.air.swdown) > 1e-8)).sum(1), daily.supplied)
    first = prefix_control(short, fields, h, q, gpp, active)
    full, gs = full_control(original, record, backend, fields, final) if mode == "free" else (0.0, 0.0)
    control = dict(
        pass_all=True,
        max_abs=max(first, full),
        gs_sum=gs,
        prefix_abs=first,
        free_abs=full if mode == "free" else None,
        **audit,
    )
    return (
        fields,
        final,
        dict(status="ok", **checks, control=control, timing=times, negative_days=int(np.sum(daily.obs[:, 0] < 0))),
    )


def inputs(root, seed, ident):
    old_root = root / assess.BASE / "assess" / "joint" / str(seed) / "long"
    original = read_json(old_root / "run.json", ORIGINAL[seed])
    fit = root / assess.BASE / "fit" / "joint" / str(seed)
    meta, active, ck = assess.verified_fit(root, fit, "long")
    verify(
        original["objective"] == "joint"
        and original["seed"] == seed
        and original["kind"] == "long"
        and original["starting"] == meta["starting"]
        and original["training_protocol"] == meta["contract"]["protocol"]
        and Path(original["fit_path"]).resolve() == fit.resolve()
        and ck["step"] == 232,
        "B21b complete B10 long reference",
    )
    assess.evaluator.verify_receipt(
        original,
        ORIGINAL[seed],
        read_json(old_root / "complete.json"),
        meta,
        ck,
        ident,
        assess.source_ids(),
        assess.batch.protocol_digest(),
    )
    roster = assess.capacity.original_roster(root, meta, active, "long")
    assess.evaluator.verify_long(original, meta, roster)
    old, new, manifests = long.frozen_references(root, roster)
    verify(
        original["physical"] == manifests and all(original["sites"][s]["status"] == "ok" for s in long.MAIN),
        "original B10 long denominator",
    )
    six = root / probe.BASE / "probe" / str(seed)
    record, digest = probe.sealed(six, seed)
    verify(
        all(record["checkpoint"][k] == v for k, v in ck.items()) and record["runtime"] == ident,
        "B21b matched six-year network",
    )
    p, norm, _ = probe.trace.batch_parents.restore(fit, meta, ck["step"])
    return old_root, original, (old, new, manifests), six, record, digest, p, norm


def physical_input(root, site, ident, refs, original, directory):
    old, new, manifests = refs
    if site in old:
        case, truth, proof = long.old_input(root, site, old[site], ident)
    else:
        row, receipt = new[site]
        case, truth, proof = long.new_input(root, row, receipt, manifests["extension_selection"], ident)
    long.verify_case(case, truth)
    verify(proof == original["physical"] and original["role"] == "main", "B21b 48-year restart and meteorology")
    np.testing.assert_array_equal(original["parameters"], case.params)
    bound = package.read_npz(directory / "reference.npz", original["reference"])
    for k in ("clock", "obs", "carbon.valid"):
        np.testing.assert_array_equal(bound[k], truth[k])
    bound["roots"] = truth["roots"]
    verify(bound["roots"].shape == (long.DAYS, 11), "B21b daily physical roots")
    return case, bound


def verify_prefix(root, site, record, case, truth, mode):
    ticket = read_json(root / mode / site / "site.json", record["receipts"][mode][site])
    arm = ticket["arms"]["base"]
    verify(
        ticket["site"] == site and ticket["mode"] == mode and arm["status"] == "ok" and arm["control"]["pass_all"],
        "B21b six-year arm",
    )
    np.testing.assert_array_equal(arm["params"], case.params)
    short = package.read_npz(root / mode / site / "base.npz", arm["sha"])
    np.testing.assert_array_equal(short["clock"], truth["clock"][: probe.trace.DAYS])
    return short


def run_site(site, path, case, truth, original, doc, six, record, p, norm, compiler):
    import jax
    from jax.experimental.checkify import JaxRuntimeError

    from . import rooted_model

    initial = jax.device_get(rooted_model.begin(p, case.state))
    lagged = probe.previous(truth["roots"], case.site.initial_roots, case.days.new_year)
    path.mkdir(exist_ok=False)
    for backend in BACKENDS:
        (path / backend).mkdir()
    report = dict(
        reference=package.save_npz(path / "reference.npz", truth),
        case=case.origin["case"],
        params=case.params.tolist(),
        forecasts={k: {} for k in BACKENDS},
        overlap={},
    )
    for mode in MODES:
        short = verify_prefix(six, site, record, case, truth, mode)
        outcomes = {}
        for backend in BACKENDS:
            tic, wall = process_time(), perf_counter()
            try:
                result = run_segments(compiler, case, p, norm, initial, lagged, mode, backend)
            except JaxRuntimeError as exc:
                fields, final = None, None
                item = dict(status="failed", reason=f"{type(exc).__name__}: {exc}")
            else:
                fields, final, item = verify_forecast(
                    case, initial, result, lagged, mode, short, original, doc, backend
                )
                del result
                if backend == "strict":
                    verify(np.all(fields["obs"][:, 0] >= 0), "negative strict forecast")
                item["periods"] = long.periods(truth["obs"], fields["obs"])
            item.update(cpu_s=process_time() - tic, wall_s=perf_counter() - wall)
            long.weak_directions.persist(path / backend, mode, fields, final, item)
            report["forecasts"][backend][mode] = item
            outcomes[backend] = fields, final, item
        overlap = long.weak_directions.overlap(outcomes["strict"], outcomes["signed"])
        if overlap["status"] == "overlap":
            verify(overlap["passed"], "strict/signed long overlap")
        report["overlap"][mode] = overlap
    return report


def evidence(record, folder):
    verify(tuple(record["sites"]) == long.MAIN, "B21b main sites")
    count = success = 0
    errors = []
    for site, doc in record["sites"].items():
        verify(
            sha(folder / site / "reference.npz") == doc["reference"]
            and tuple(doc["forecasts"]) == BACKENDS
            and tuple(doc["overlap"]) == MODES,
            "B21b site",
        )
        for backend, archived in doc["forecasts"].items():
            verify(tuple(archived) == MODES, "B21b factorial grid")
            for mode, item in archived.items():
                count += 1
                daily = folder / site / backend / (mode + ".npz")
                end = folder / site / backend / (mode + "-end.npz")
                if item["status"] == "failed":
                    verify(item["reason"] and not daily.exists() and not end.exists(), "B21b failure status")
                    continue
                control = item["control"]
                verify(
                    item["status"] == "ok"
                    and sha(daily) == item["daily"]
                    and sha(end) == item["final"]
                    and item["last_clock"] == long.END_CLOCK
                    and max(item["closure"].values()) < 1e-8
                    and len(item["periods"]["annual"]) == 48
                    and control["pass_all"]
                    and control["year_openings"] == 48
                    and 0 <= control["max_abs"] <= 1e-8
                    and (control["free_abs"] is not None) == (mode == "free"),
                    "B21b forecast receipt",
                )
                errors.append(control["max_abs"])
                success += 1
    verify(count == 64, "B21b denominator")
    return dict(total=count, ok=success, failed=count - success, max_abs=max(errors, default=None))


def sealed(root, seed):
    folder = root / BASE / str(seed)
    stamp = read_json(folder / "complete.json")
    r = read_json(folder / "run.json", stamp["run"])
    verify(
        seed in SEEDS
        and r["phase"] == "long"
        and r["seed"] == seed
        and r["protocol"] == sha(PLAN) == PLAN_SHA
        and r["parent"] == ORIGINAL[seed]
        and r["physics"] == long.long_panel.PHYSICS
        and r["source"] == scripts(SOURCES)
        and r["backend"] == "cpu"
        and r["precision"] == "float64"
        and not (folder / "failure.json").exists()
        and stamp["sites"] == 8
        and evidence(r, folder) == r["summary"],
        "B21b completed long probe",
    )
    original = root / assess.BASE / "assess" / "joint" / str(seed) / "long"
    long_record = read_json(original / "run.json", r["parent"])
    verify(
        read_json(original / "complete.json")["run"] == r["parent"]
        and r["runtime"] == long_record["runtime"]
        and all(r["checkpoint"][k] == v for k, v in long_record["fit"].items()),
        "B21b long source",
    )
    short, digest = probe.sealed(root / probe.BASE / "probe" / str(seed), seed)
    verify(r["probe"] == digest and short["checkpoint"] == r["checkpoint"], "B21b source identity")
    return r, stamp["run"]


def run(args):
    tic, wall = process_time(), perf_counter()
    proc, ident = runtime(args)
    ids = identity(args)
    probe.trace.batch_parents.check_runtime(args, ids)
    root, seed, path = args.root, args.seed, args.output
    verify(
        root.resolve() == assess.ROOT.resolve()
        and path.resolve() == (root / BASE / str(seed)).resolve()
        and sha(PLAN) == PLAN_SHA
        and not path.exists(),
        "B21b path or plan",
    )
    orig, old, refs, six, record, digest, p, norm = inputs(root, seed, ident)
    r = dict(
        **ids,
        runtime=ident,
        source=scripts(SOURCES),
        phase="long",
        protocol=PLAN_SHA,
        seed=seed,
        parent=ORIGINAL[seed],
        checkpoint=record["checkpoint"],
        probe=digest,
        sites={},
        builds={},
    )
    compiler = probe.trace.signed_audit.Compiler(r["builds"])
    path.mkdir(parents=True, exist_ok=False)

    def save():
        mem = proc.memory_info()
        r.update(
            cpu_s=process_time() - tic,
            wall_s=perf_counter() - wall,
            peak_mib=mem.peak_wset / 2**20,
            private_mib=mem.peak_pagefile / 2**20,
        )
        write(path / "run.json", r)

    try:
        for site in long.MAIN:
            doc = old["sites"][site]
            case, truth = physical_input(root, site, ident, refs, doc, orig / site)
            r["sites"][site] = run_site(
                site, path / site, case, truth, orig / site, doc, six, record, p, norm, compiler
            )
            del case, truth
            save()
            print(seed, site, round(r["cpu_s"], 2), round(r["private_mib"], 2), flush=True)
        r["summary"] = evidence(r, path)
        verify(
            sha(orig / "run.json") == ORIGINAL[seed]
            and sha(six / "run.json") == digest
            and scripts(SOURCES) == r["source"]
            and sha(PLAN) == PLAN_SHA
            and proc.cpu_affinity() == [args.cpu],
            "B21b changed inputs",
        )
        save()
        write(path / "complete.json", dict(run=sha(path / "run.json"), sites=len(long.MAIN)))
        print("complete", r["summary"], flush=True)
    except Exception as exc:
        write(
            path / "failure.json",
            dict(
                site=site,
                reason=repr(exc),
                source=r["source"],
                cpu_s=process_time() - tic,
                wall_s=perf_counter() - wall,
            ),
        )
        raise


if __name__ == "__main__":
    run(cli)
