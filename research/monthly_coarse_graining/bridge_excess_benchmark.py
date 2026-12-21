"""B7c. Paired CPU timings and local log-parameter derivatives of autonomous 3-year forecasts."""

import argparse
from pathlib import Path
from statistics import median
from time import perf_counter, process_time
from types import SimpleNamespace


def options():
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "cache", "output"):
        cli.add_argument("--" + k, type=Path, required=True)
    cli.add_argument("--cpu", type=int, required=True)
    return cli.parse_args()


if __name__ == "__main__":
    import psutil

    args = options()
    psutil.Process().cpu_affinity([args.cpu])

# ruff: noqa: E402
import jax
import jax.numpy as jnp
import numpy as np
from jax.experimental.checkify import JaxRuntimeError

from . import bridge_excess_live as live
from . import bridge_report as audit
from . import daily_inverse as obs
from . import forecast_probe as probe
from . import shared_gradient as grad
from .bridge_excess_live import floor, head, read, trace
from .compact_audit import read_json, sha
from .compact_run import PARAMS, interval, measured
from .delivery_capture import verify
from .fit_horizon import write
from .fit_water import identity, scripts
from .memory_inputs import runtime

PLAN = Path(__file__).with_name("BRIDGE_EXCESS_TRANSFER_PROTOCOL.md")
CONTRACT = "45cee4dc8bb72099ce45bfcdfd90e86807d599a2efd4f9e02b05c8f115a21c01"
PASSED = "aea9d23226be02418bbe2db56c3dd052fe5decc0f7e17eefddbbc6aec8a37155"
SITE = "021.0-111.0"
N = 1095
REPEATS = 6
MODES = ("old", "coupled")
SOURCES = tuple(dict.fromkeys(live.SOURCES + probe.SOURCES + ("bridge_report", "bridge_excess_benchmark")))


def advance(logs, site, column, params, days, p, norm, new_head):
    """Both native checked integrations include full weather encoding and initialization."""
    effective = params * jnp.exp(logs)
    if new_head is None:
        return trace.trace(site, column, effective, days, p, norm)
    return live.forecast(site, column, effective, days, p, norm, new_head)


def forward(logs, *values):
    return obs.observe(advance(logs, *values)[1].obs)


def four_jvps(fn, point, *args):
    def one(d):
        return jax.jvp(lambda x: fn(x, *args), (point,), (d,))

    return jax.vmap(one, out_axes=(None, 1))(jnp.eye(4, dtype=point.dtype))


def matrix(logs, *values):
    return four_jvps(forward, logs, *values)


def reverse(logs, weights, *values):
    return jax.value_and_grad(lambda x: jnp.vdot(weights, forward(x, *values)))(logs)


def validate_prefix(result, case, p, archive, physical):
    """Check the full boundary archive available for the shared prefix, including cross-year inlets."""
    final, daily, end, roots, gpp, active = result
    initial = jax.device_get(live.signed_rooted.model.begin(p, case.state))
    fields = trace.package.flatten(daily)
    diag = trace.daily_run.audit(fields, initial, final)
    verify(np.all(fields["carbon.live_carbon"] >= 0), "negative live carbon stock")
    expected = dict(
        clock=daily.clock,
        obs=daily.obs,
        roots=roots,
        active=active,
        gpp=gpp,
        growth=end.growth,
        qsurf=trace.inlet(initial.qsurf, end.qsurf),
        humrel=trace.inlet(initial.humrel, end.humrel),
    )
    for key in trace.PROFILES:
        expected[key] = trace.layer_sums(np.asarray(getattr(end, key)) - physical[key][:N])
    expected["profile_switch"] = ((end.shumdiag > 0) != (physical["shumdiag"][:N] > 0)).sum(1).astype(np.uint8)
    np.testing.assert_array_equal(final.roots, roots[-1])
    np.testing.assert_array_equal(final.humrel, archive["humrel"][N, 0])
    np.testing.assert_array_equal(final.qsurf, archive["qsurf"][N, 0])
    np.testing.assert_array_equal(daily.active, active.sum(1))
    np.testing.assert_allclose(daily.obs[:, 0], gpp.sum(1), atol=1e-12, rtol=1e-13)
    matches = {k: floor.b.compare(archive[k][:N], x) for k, x in expected.items()}
    verify(all(not a["mismatch"] for a in matches.values()), "archived six-year forecast prefix")
    diag.update(prefix=matches, negative_days=int((daily.obs[:, 0] < 0).sum()))
    return fields, diag


def masks(result, case):
    _, daily, end, roots, _, active = result
    h = trace.inlet(case.state.fast.humrel, end.humrel)
    supply = (h > 1e-8) & (case.days.air.swdown[:N] > 1e-8)
    np.testing.assert_array_equal(supply.sum(1), daily.supplied)
    return SimpleNamespace(
        emitted=end.shumdiag > 0,
        supply=supply,
        assimilation=active,
        roots=roots > 0,
        allocation=daily.carbon.limit_w < daily.carbon.limit_n,
        zero=daily.obs[:, 0] == 0,
    )


def summary(values):
    return dict(low=min(values), median=median(values), high=max(values))


def measure(cache, records, order, values, weights):
    """Alternate order in six warm measurement blocks. No parameter labels enter forecast."""
    x = np.zeros(4)
    outputs = {m: {} for m in order}
    for key, fn in (("forward", forward), ("jvp", matrix), ("vjp", reverse)):
        built, inputs = {}, {}
        for m in order:
            args = (x, weights, *values[m]) if key == "vjp" else (x, *values[m])
            built[m], timing = cache.build(m + "." + key, fn, *args)
            inputs[m] = args
            records[m]["builds"][key] = timing
            outputs[m][key], warm = cache.call(built[m], *args)
            records[m]["timings"][key] = dict(warm=warm, measurements=[])
        for r in range(REPEATS):
            for i, m in enumerate(order if r % 2 == 0 else order[::-1]):
                out, timing = cache.call(built[m], *inputs[m])
                jax.tree.map(np.testing.assert_array_equal, out, outputs[m][key])
                records[m]["timings"][key]["measurements"].append(dict(block=r, position=i, **timing))
        for m in order:
            t = records[m]["timings"][key]
            t.update({k: summary([a[k] for a in t["measurements"]]) for k in ("cpu_s", "wall_s")})
            print(m, key, t["cpu_s"], flush=True)
    return jax.device_get(outputs)


def check(cache, mode, values, case, archive, physical, result, record, folder, sigma, weights):
    """The diagnostic executable returns branch masks and raw profiles outside speed measurements."""
    x = np.zeros(4)
    y, jac = result["jvp"]
    s, gradient = result["vjp"]
    verify(y.shape == (78,) and jac.shape == (78, 4) and gradient.shape == (4,), "observation or parameter layout")
    verify(all(np.isfinite(v).all() for v in (y, jac, gradient, s)), "non-finite automatic derivative")
    np.testing.assert_allclose(result["forward"], y, atol=1e-9, rtol=1e-10)
    np.testing.assert_allclose(np.dot(weights, y), s, atol=1e-9, rtol=1e-10)
    exe, record["builds"]["diagnostic"] = cache.build(mode + ".diagnostic", advance, x, *values)
    raw, record["probe_time"] = cache.call(exe, x, *values)
    raw = jax.device_get(raw)
    fields, diag = validate_prefix(raw, case, values[4], archive, physical)
    np.testing.assert_allclose(obs.observe(fields["obs"]), y, atol=1e-9, rtol=1e-10)
    ref = masks(raw, case)
    record.update(audit=diag, mask_shapes={k: list(np.shape(getattr(ref, k))) for k in probe.MASKS})
    arrays = dict(jacobian=jac, observations=y, gradient=gradient, sigma=sigma, weights=weights)
    arrays.update(probe.masks("base", ref))
    trials, changes, failures = [], [], []
    for h in grad.STEPS:
        cols = []
        for a, name in enumerate(PARAMS):
            endpoints = []
            for sign in (-1, 1):
                item = dict(axis=name, step=h, sign=sign)
                try:
                    raw, timing = cache.call(exe, x + sign * h * np.eye(4)[a], *values)
                    raw = jax.device_get(raw)
                    change = np.asarray(obs.observe(raw[1].obs))
                    if not np.isfinite(change).all():
                        raise FloatingPointError("nonfinite trial")
                except (JaxRuntimeError, FloatingPointError) as exc:
                    endpoints.append(None)
                    failures.append(dict(**item, reason=f"{type(exc).__name__}: {exc}"))
                    continue
                endpoints.append(change)
                other = masks(raw, case)
                prefix = f"{h}.{a}.{sign}"
                arrays[prefix + ".observations"] = change
                arrays.update(probe.masks(prefix, other))
                changes.append(dict(**item, timing=timing, events=grad.events(ref, other)))
            cols.append(probe.central(endpoints, h))
        trials.append(np.stack(cols, axis=1))
    finite = np.stack(trials)
    agreement = grad.agreement(jac, gradient, finite, sigma, weights)
    folder.mkdir(parents=True, exist_ok=False)
    record.update(
        branch_changes=changes,
        fd_failures=failures,
        agreement=agreement,
        daily=trace.package.save_npz(folder / "daily.npz", fields),
        arrays=trace.package.save_npz(folder / "derivatives.npz", arrays),
    )
    probe.readback(folder, record)
    return agreement


def prepare(args, data, ident, base, seed, origin):
    p, norm, ck = trace.weights(args.root, ident, data, "extended", seed)
    pr = base / "trace/extended" / str(seed)
    scan, old = read.trace_receipt(pr, ident, data, "extended", seed, False)
    case, folder, row, ticket = floor.b3_site(data, SITE, pr, scan)
    phi, receipt = live.candidate(args.root, seed, ck, data.rows)
    path = base / "excess/live" / str(seed)
    new, key = live.sealed(path, seed)
    entry = read_json(path / SITE / "site.json", new["receipts"][SITE])
    verify(
        old == origin["old"] == new["trace"]
        and key == origin["coupled"]
        and new["runtime"] == ident
        and new["checkpoint"] == scan["checkpoint"] == ck
        and new["head"] == receipt
        and entry["site"] == SITE
        and entry["reference"] == ticket["reference"]
        and entry["case"] == ticket["case"]
        and entry["arms"]["base"]["parent"] == ticket["arms"]["base"]["sha"],
        "B3 or B7b provenance",
    )
    archives, parents = {}, {}
    for m, folder_in, r in (("old", pr, ticket), ("coupled", path, entry)):
        arm = r["arms"]["base"]
        verify(arm["status"] == "ok", "unavailable base")
        np.testing.assert_array_equal(arm["params"], case.params)
        archives[m] = read.load_forecast(folder_in / SITE / "base.npz", arm, case)
        parents[m] = arm["sha"]
    actual, physical = trace.shared_data.reference(folder, row, case, "base")
    np.testing.assert_array_equal(actual, case.params)
    verify(actual.shape == (4,) and np.all(actual > 0) and physical["carbon.valid"].all(), "parameter or reference")
    days = interval(case.days, int(case.state.clock), 0, N)
    values = jax.block_until_ready(jax.device_put((case.site, case.state, case.params, days, p, norm, phi)))
    sigma = obs.normalize(obs.observe(physical["obs"][:N]))
    weights = np.linspace(0.5, 1.5, 78) / (78 * sigma)
    record = dict(
        seed=seed,
        case=row["case"],
        reference=row["arms"]["base"],
        params=actual.tolist(),
        checkpoint=ck,
        candidate=receipt,
        forecasts=parents,
        models={m: dict(builds={}, timings={}) for m in MODES},
    )
    return case, {"old": (*values[:-1], None), "coupled": values}, archives, physical, sigma, weights, record


def tables(folder, result):
    times, differences = [], []
    for seed in head.SEEDS:
        group = result["seeds"][str(seed)]
        for m, r in group["models"].items():
            key = dict(seed=seed, mode=m)
            _, jac, sigma = probe.readback(folder / str(seed) / m, r)
            z = trace.package.read_npz(folder / str(seed) / m / "derivatives.npz", r["arrays"])
            for name, t in r["timings"].items():
                b = r["builds"][name]
                times.append(
                    dict(
                        **key,
                        kind=name,
                        lower_s=b.get("lower", {}).get("cpu_s", 0.0),
                        compile_s=b.get("compile", {}).get("cpu_s", 0.0),
                        reused=b["reused"],
                        warm_s=t["warm"]["cpu_s"],
                        **{a + "_" + u: v for a in ("cpu_s", "wall_s") for u, v in t[a].items()},
                    )
                )
            for i, h in enumerate(grad.STEPS):
                for a, name in enumerate(PARAMS):
                    prefix = f"{h}.{a}."
                    sides = [z.get(prefix + str(k) + ".observations") for k in (-1, 1)]
                    missing = sum(s is None for s in sides)
                    changes = [c for c in r["branch_changes"] if c["step"] == h and c["axis"] == name]
                    verify(len(changes) == 2 - missing, "side count")
                    info = dict(
                        **key,
                        axis=name,
                        log_step=h,
                        missing=missing,
                        changed_sides=sum(not c["events"]["observed_fixed"] for c in changes),
                        misses=r["agreement"]["fd_misses"][i][a],
                        max_scaled=r["agreement"]["fd_max_scaled"][i][a],
                        jvp_projection=r["agreement"]["dot"][a],
                        reverse=r["agreement"]["reverse"][a],
                    )
                    if not missing:
                        fd = probe.central(sides, h)
                        delta = (fd - jac[:, a]) / sigma
                        info.update(
                            fd_projection=float(z["weights"] @ fd),
                            max_sigma_gap=float(abs(delta).max()),
                            max_observation=int(abs(delta).argmax()),
                            norm_jvp=float(np.linalg.norm(jac[:, a] / sigma)),
                            norm_defect=float(np.linalg.norm(delta)),
                        )
                    differences.append(info)
    verify(len(differences) == 48 and len(times) == 12, "complete summary")
    return dict(TIMES=times, DIFFERENCES=differences)


def run(args):
    c, t = process_time(), perf_counter()
    proc, ident = runtime(args)
    ids = identity(args)
    trace.batch_parents.check_runtime(args, ids)
    base = args.root / live.cache.fit.BASE
    parent = read_json(base / "excess/live_summary/run.json", PASSED)
    verify(
        sha(PLAN) == CONTRACT
        and parent["passed"]
        and parent["runtime"] == ident
        and read_json(base / "excess/live_summary/complete.json")["run"] == PASSED,
        "B7c eligibility",
    )
    data, loading = measured(trace.inputs, args.root, ident)
    record = dict(
        **ids,
        runtime=ident,
        source=scripts(SOURCES),
        protocol=CONTRACT,
        parent=PASSED,
        site=SITE,
        days=N,
        coordinates="delta_log",
        axes=PARAMS,
        steps=grad.STEPS,
        repeats=REPEATS,
        loading=loading,
        seeds={},
    )
    store = grad.Cache(proc)
    args.output.mkdir(parents=True, exist_ok=False)
    try:
        for seed, order in zip(head.SEEDS, (MODES, MODES[::-1]), strict=True):
            pack, preparation = measured(prepare, args, data, ident, base, seed, parent["inputs"][str(seed)])
            case, values, archives, physical, sigma, weights, group = pack
            record["seeds"][str(seed)] = group
            group.update(preparation=preparation, order=order)
            results = measure(store, group["models"], order, values, weights)
            for m in order:
                model = group["models"][m]
                check_result, model["verification"] = measured(
                    check,
                    store,
                    m,
                    values[m],
                    case,
                    archives[m],
                    physical,
                    results[m],
                    model,
                    args.output / str(seed) / m,
                    sigma,
                    weights,
                )
                print(seed, m, check_result, flush=True)
            write(args.output / "run.json", record)
        rows = tables(args.output, record)
        files = {k: audit.save(args.output / f"BRIDGE_EXCESS_CPU_{k}.tsv", v) for k, v in rows.items()}
        verify(proc.cpu_affinity() == [args.cpu] and record["source"] == scripts(SOURCES), "resource or code change")
        record.update(files=files, peak_mib=store.check_memory(), cpu_s=process_time() - c, wall_s=perf_counter() - t)
        write(args.output / "run.json", record)
        saved = read_json(args.output / "run.json")
        verify(tables(args.output, saved) == rows, "on-disk derivative readback")
        write(args.output / "complete.json", dict(run=sha(args.output / "run.json")))
        print(record["cpu_s"], record["peak_mib"], files, flush=True)
    except Exception as error:
        write(args.output / "failure.json", dict(reason=repr(error), history=record, cost=process_time() - c))
        raise


if __name__ == "__main__":
    run(args)
