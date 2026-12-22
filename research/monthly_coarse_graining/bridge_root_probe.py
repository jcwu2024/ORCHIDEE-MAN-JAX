"""B21. Factorial overnight root interventions in the complete signed B10 hybrid."""

import argparse
import os
from pathlib import Path
from time import perf_counter, process_time

SEEDS = (43, 71)
MODES = ("free", "network", "uptake", "both")
PHASES = ("pilot", "probe")
ORIGINAL = {
    43: "571c5d7b89bb7849ab61a3dad552222decd11b4d889d24f54be9760d29dd0d01",
    71: "2cdc48cb671fe926a9ee7f125dfb9961b0c8a401abd501b0057caf29d553bb34",
}
PLAN = Path(__file__).with_name("BRIDGE_ROOT_PROTOCOL.md")
PLAN_SHA = "b61d327b1678b29eb936339f63820d2d75aabc6eeb30e54d3e866921af3d6d8f"
ATOL = 1e-8


def options():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "cache", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--seed", type=int, choices=SEEDS, required=True)
    parser.add_argument("--phase", choices=PHASES, required=True)
    parser.add_argument("--cpu", type=int, required=True)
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

from . import bridge_pair_process as parent
from . import bridge_read as read
from . import bridge_trace as trace
from .compact_audit import read_json, sha
from .delivery_capture import verify
from .fit_horizon import write
from .fit_water import identity, scripts
from .memory_inputs import runtime

BASE = parent.BASE.parent / "root"
SOURCES = tuple(
    dict.fromkeys(
        (
            *parent.SOURCES,
            "rooted_boundary",
            "rooted_model",
            "root_replay",
            "architecture_model",
            "signed_rooted",
            "bridge_metrics",
            "bridge_read",
            "bridge_root_probe",
        )
    )
)


def flags(mode):
    verify(mode in MODES, "unknown B21 condition")
    return np.asarray([mode in ("network", "both"), mode in ("uptake", "both")], dtype=bool)


def previous(roots, initial, annual):
    """Use only the previous day; every year opens with the site's physical initial root vector."""
    roots, initial, annual = map(np.asarray, (roots, initial, annual))
    verify(
        roots.shape == (len(annual), 11)
        and initial.shape == (11,)
        and annual.dtype == np.bool_
        and annual.shape == (len(roots),)
        and len(roots) > 0,
        "B21 shape",
    )
    np.testing.assert_array_equal(annual, np.arange(len(annual)) % 365 == 0)
    verify(
        np.isfinite(roots).all()
        and np.all(roots >= 0)
        and np.all(roots[:, 0] == 0)
        and initial[0] == 0
        and np.all(initial >= 0)
        and abs(initial.sum() - 1) < 1e-10,
        "B21 physical root values",
    )
    np.testing.assert_allclose(roots.sum(1), 1.0, atol=1e-10, rtol=0)
    lagged = np.vstack((initial, roots[:-1]))
    lagged[annual] = initial
    return lagged


def select(own, physical, initial, annual, use):
    import jax.numpy as jnp

    # Hard reset precedes both selections, regardless of the diagnostic.
    own = jnp.where(annual, initial, own)
    physical = jnp.where(annual, initial, physical)
    return jnp.where(use[0], physical, own), jnp.where(use[1], physical, own)


def integrate(site, column, params, days, p, norm, lagged, use):
    """Only the two entering vectors can change. Recompute the original half-hour operator."""
    import jax
    import jax.numpy as jnp
    from jax.experimental import checkify

    from . import architecture_model
    from . import rooted_model as model

    encoded = model.encode(p, norm, days)
    if (
        params.shape != (4,)
        or encoded.end_clock.shape != (trace.DAYS,)
        or lagged.shape != (trace.DAYS, 11)
        or use.shape != (2,)
        or use.dtype != jnp.bool_
    ):
        raise ValueError("B21 requires whole six-year training episodes")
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
        net_roots, physical = select(state.roots, truth, site.initial_roots, day.new_year, use)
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
        plant, daily, exchange = architecture_model.signed_living(site, state, params, day, fields)
        new = model.State(plant, memory, h[-1], y.qsurf[-1], state.inundation, day.end_clock, roots)
        return new, (daily, y, roots, exchange.gpp, exchange.assimilate, net_roots, physical)

    return jax.lax.scan(step, model.begin(p, column), (encoded, lagged))


def check_used(roots, ground, initial, annual, mode, network, physical):
    """Independent host check with explicit previous day, annual reset and day-end support."""
    own = previous(roots, initial, annual)
    for k, got in enumerate((network, physical)):
        wanted = ground if flags(mode)[k] else own
        np.testing.assert_array_equal(got, wanted)
        np.testing.assert_array_equal(got[annual], np.broadcast_to(initial, got[annual].shape))
    verify(not ((roots > 0) & (physical == 0)).any(), "regained support during a day")
    return dict(different_days=int(np.any(network != physical, axis=1).sum()), year_openings=int(annual.sum()))


def compare(reference, payload, full):
    """Every saved B10 field in free, all day-one series in each other mode."""
    verify(set(reference) == set(payload), "B21 forecast fields differ")
    maximum = 0.0
    checked = 0
    exact = 0
    for k, x in reference.items():
        a, b = np.asarray(x), np.asarray(payload[k])
        verify(a.shape == b.shape and a.dtype == b.dtype, "B21 control " + k)
        if not full:
            if k.startswith("column."):
                continue
            verify(a.shape[0] == trace.DAYS, "expected daily B21 forecast")
            a, b = a[:1], b[:1]
        if a.dtype.kind in "iub":
            np.testing.assert_array_equal(a, b)
        if k in ("roots", "column.roots", "humrel", "column.humrel", "obs", "gpp", "growth"):
            np.testing.assert_array_equal(np.sign(a), np.sign(b))
        if k in ("humrel", "column.humrel"):
            np.testing.assert_array_equal(a > 1e-8, b > 1e-8)
        v = float(np.max(np.abs(a.astype(float) - b.astype(float)), initial=0.0))
        verify(0 <= v <= ATOL, ("B21 control mismatch", k, v))
        maximum = max(maximum, v)
        checked += a.size
        exact += int(np.count_nonzero(a == b))
    verify(checked > 0, "no B21 controls")
    return dict(pass_all=True, mismatch=0, max_abs=maximum, checked=int(checked), exact=exact, full=full)


def forecast(compiler, case, params, p, norm, initial, physical, mode):
    import jax

    args = (case.site, case.state, params, case.days, p, norm, physical, flags(mode))
    out, timing = compiler.run("roots", integrate, *args)
    end, (daily, y, roots, gpp, active, network, layer) = jax.device_get(out)
    annual = np.asarray(case.days.new_year)
    used = check_used(roots, physical, np.asarray(case.site.initial_roots), annual, mode, network, layer)
    audit = trace.daily_run.audit(trace.package.flatten(daily), initial, end)
    audit.update(timing=timing, negative_days=int((daily.obs[:, 0] < 0).sum()), uses=used)
    np.testing.assert_array_equal(daily.clock, case.days.end_clock)
    np.testing.assert_allclose(gpp.sum(1), daily.obs[:, 0], atol=1e-12, rtol=1e-13)
    np.testing.assert_array_equal(active.sum(1), daily.active)
    np.testing.assert_array_equal(gpp[~active], 0.0)
    np.testing.assert_array_equal(roots[-1], end.roots)
    np.testing.assert_array_equal(y.humrel[-1, -1], end.humrel)
    np.testing.assert_array_equal(y.qsurf[-1, -1], end.qsurf)
    h, q = trace.inlet(initial.humrel, y.humrel), trace.inlet(initial.qsurf, y.qsurf)
    np.testing.assert_allclose(h.mean(1), daily.h_mean, atol=1e-12, rtol=0)
    np.testing.assert_allclose(q.min(1), daily.min_q, atol=1e-12, rtol=0)
    light = np.asarray(case.days.air.swdown) > 1.0e-8
    np.testing.assert_array_equal(((h > 1.0e-8) & light).sum(1), daily.supplied)
    values = dict(
        clock=daily.clock,
        obs=daily.obs,
        humrel=h,
        qsurf=q,
        growth=y.growth,
        roots=roots,
        gpp=gpp,
        active=active,
        shumdiag=y.shumdiag,
        stempdiag=y.stempdiag,
    )
    verify(all(np.isfinite(x).all() for x in values.values()), "B21 non-finite")
    return values, trace.package.flatten(dict(column=end)), audit


def station(path, site, data, orig, r, compiler, p, norm):
    import jax
    from jax.experimental.checkify import JaxRuntimeError

    from . import rooted_model

    case = data.case(site)
    initial = jax.device_get(rooted_model.begin(p, case.state))
    _, _, folder, row = data.paths[(site, 6)]
    source = read_json(orig / site / "site.json", r["receipts"][site])
    verify(
        source["site"] == site
        and source["case"] == row["case"]
        and source["reference"] == row["arms"]
        and source["report"] == row["report"]
        and tuple(source["arms"]) == read.ARMS,
        "B21 B10 site provenance",
    )
    base = {m: {} for m in MODES}
    records = {
        m: dict(site=site, case=row["case"], reference=row["arms"], report=row["report"], mode=m, arms={})
        for m in MODES
    }
    for m in MODES:
        (path / m / site).mkdir(parents=True, exist_ok=False)
    for arm in read.ARMS:
        a = source["arms"][arm]
        old = read.load_forecast(orig / site / (arm + ".npz"), a, case)
        params, z = trace.shared_data.reference(folder, row, case, arm)
        np.testing.assert_array_equal(a["params"], params)
        np.testing.assert_array_equal(params, case.params * np.asarray(trace.shared_data.ARMS[arm]))
        np.testing.assert_array_equal(z["clock"], case.days.end_clock)
        verify(z["carbon.valid"].all() and np.abs(z["carbon.balance"]).max() < ATOL, "invalid B21 teacher")
        ground = previous(z["roots"], case.site.initial_roots, case.days.new_year)
        for m in MODES:
            tic, wall = process_time(), perf_counter()
            dest = path / m / site / (arm + ".npz")
            try:
                pred, terminal, audit = forecast(compiler, case, params, p, norm, initial, ground, m)
            except JaxRuntimeError as exc:
                if m == "free":
                    raise
                entry = dict(status="failed", reason=str(exc), params=params.tolist())
            else:
                digest = trace.archive(dest, pred, terminal, z, arm, base[m])
                del pred, terminal
                entry = dict(status="ok", sha=digest, params=params.tolist(), **audit)
                saved = read.load_forecast(dest, entry, case)
                control = old
                if m != "free" and arm != "base" and not base[m]:
                    # A failed base has no usable profile delta. Preserve every surviving arm.
                    control = {k: v for k, v in old.items() if not k.endswith("_delta")}
                entry["control"] = compare(control, saved, m == "free")
                del saved
            entry.update(cpu_s=process_time() - tic, wall_s=perf_counter() - wall)
            records[m]["arms"][arm] = entry
    stamps = {}
    for m, doc in records.items():
        for k in ("cpu_s", "wall_s"):
            doc[k] = sum(a[k] for a in doc["arms"].values())
        target = path / m / site / "site.json"
        write(target, doc)
        stamps[m] = sha(target)
    return stamps, records


def check_tickets(path, r):
    total, failed, worst = 0, 0, 0.0
    verify(tuple(r["receipts"]) == MODES, "B21 condition order")
    for m in MODES:
        verify(list(r["receipts"][m]) == r["sites"], "B21 condition grid")
        for site, digest in r["receipts"][m].items():
            doc = read_json(path / m / site / "site.json", digest)
            verify(doc["site"] == site and doc["mode"] == m and tuple(doc["arms"]) == read.ARMS, "B21 receipt fields")
            for arm, t in doc["arms"].items():
                target = path / m / site / (arm + ".npz")
                total += 1
                if t["status"] == "failed":
                    verify(t["reason"] and m != "free" and not target.exists(), "unrecorded B21 failure")
                    failed += 1
                    continue
                c = t["control"]
                verify(
                    t["status"] == "ok"
                    and target.is_file()
                    and c["full"] == (m == "free")
                    and c["pass_all"]
                    and c["mismatch"] == 0
                    and 0 <= c["max_abs"] <= ATOL
                    and c["checked"] > 0
                    and t["uses"]["year_openings"] == 6
                    and (m not in ("free", "both") or t["uses"]["different_days"] == 0)
                    and max(t["closure"].values()) < ATOL
                    and t["last_clock"] == 140160,
                    "B21 control evidence",
                )
                worst = max(worst, c["max_abs"])
    return dict(count=total, failed=failed, max_abs=worst)


def sealed(folder, seed, phase="probe"):
    stamp = read_json(folder / "complete.json")
    r = read_json(folder / "run.json", stamp["run"])
    sites = r["sites"]
    verify(
        phase in PHASES
        and seed in SEEDS
        and r["phase"] == phase
        and r["seed"] == seed
        and r["physics"] == trace.replay.PHYSICS
        and r["parent"] == ORIGINAL[seed]
        and r["source"] == scripts(SOURCES)
        and r["protocol"] == sha(PLAN) == PLAN_SHA
        and len(sites) == len(set(sites)) == stamp["sites"] == (1 if phase == "pilot" else 58)
        and sites[0] == trace.REFERENCE
        and r["checkpoint"]["step"] == 232
        and not (folder / "failure.json").exists()
        and r["backend"] == "cpu"
        and r["precision"] == "float64",
        "B21 signed intervention identity",
    )
    verify(
        r["summary"] == check_tickets(folder, r) and r["summary"]["count"] == 20 * len(sites), "B21 incomplete evidence"
    )
    return r, stamp["run"]


def run(args):
    start, wall = process_time(), perf_counter()
    proc, ident = runtime(args)
    ids = identity(args)
    trace.batch_parents.check_runtime(args, ids)
    seed, phase, path = args.seed, args.phase, args.output
    verify(
        seed in SEEDS
        and phase in PHASES
        and path.resolve() == (args.root / BASE / phase / str(seed)).resolve()
        and sha(PLAN) == PLAN_SHA
        and not path.exists(),
        "B21 registration",
    )
    data = trace.inputs(args.root, ident)
    orig = args.root / parent.BASE / "process/joint" / str(seed)
    old, digest = parent.sealed(orig, "joint", seed)
    args.objective = "joint"
    p, norm, ck = parent.weights(args, ident, data)
    sites = [trace.REFERENCE] + [s for s in data.rows if s != trace.REFERENCE]
    verify(
        old["checkpoint"] == ck
        and old["selection"] == data.evidence
        and old["runtime"] == ident
        and digest == ORIGINAL[seed]
        and old["sites"] == sites,
        "B21 frozen B10 source",
    )
    prior = None
    if phase == "pilot":
        sites = sites[:1]
    else:
        pilot, prior = sealed(args.root / BASE / "pilot" / str(seed), seed, "pilot")
        verify(
            pilot["runtime"] == ident and pilot["checkpoint"] == ck and pilot["selection"] == data.evidence,
            "B21 pilot identity",
        )
    record = dict(
        **ids,
        phase=phase,
        seed=seed,
        parent=digest,
        protocol=PLAN_SHA,
        source=scripts(SOURCES),
        sites=sites,
        selection=data.evidence,
        checkpoint=ck,
        runtime=ident,
        pilot=prior,
        builds={},
        receipts={m: {} for m in MODES},
        failed=[],
    )
    compiler = trace.signed_audit.Compiler(record["builds"])
    path.mkdir(parents=True, exist_ok=False)

    def save():
        mem = proc.memory_info()
        record.update(
            cpu_s=process_time() - start,
            wall_s=perf_counter() - wall,
            peak_mib=mem.peak_wset / 2**20,
            private_mib=mem.peak_pagefile / 2**20,
        )
        write(path / "run.json", record)

    try:
        for i, site in enumerate(sites, 1):
            proofs, items = station(path, site, data, orig, old, compiler, p, norm)
            for m in MODES:
                record["receipts"][m][site] = proofs[m]
                record["failed"].extend([site, m, arm] for arm, v in items[m]["arms"].items() if v["status"] != "ok")
            save()
            if i == len(sites) or i % 3 == 0:
                print(
                    phase,
                    seed,
                    i,
                    len(record["failed"]),
                    round(record["cpu_s"], 2),
                    round(record["private_mib"], 2),
                    flush=True,
                )
        summary = check_tickets(path, record)
        verify(
            len(record["failed"]) == summary["failed"]
            and summary["count"] == len(sites) * 20
            and proc.cpu_affinity() == [args.cpu]
            and parent.sealed(orig, "joint", seed)[1] == digest
            and sha(args.root / ck["folder"] / "run.json") == ck["report"]
            and scripts(SOURCES) == record["source"]
            and sha(PLAN) == PLAN_SHA,
            "B21 changed inputs",
        )
        record["summary"] = summary
        save()
        write(path / "complete.json", dict(run=sha(path / "run.json"), sites=len(sites)))
        print("complete", seed, summary, sealed(path, seed, phase)[1], flush=True)
    except Exception as exc:
        write(
            path / "failure.json",
            dict(
                site=site,
                reason=repr(exc),
                source=record["source"],
                cpu_s=process_time() - start,
                wall_s=perf_counter() - wall,
            ),
        )
        raise


if __name__ == "__main__":
    run(cli)
