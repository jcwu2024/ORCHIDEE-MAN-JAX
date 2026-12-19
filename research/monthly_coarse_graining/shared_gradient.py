"""Training-partition parameter gradient audit for pluggable daily models.

Backends provide ``name``, ``sources``, ``load_fit``, ``begin``, ``encode`` and
``scan``. Inputs and all parameter perturbations start from one numerical case.
Only the physical baseline label is read; no held-out parameter arms are used.
"""

import argparse
import json
import os
from pathlib import Path
from time import perf_counter, process_time
from typing import NamedTuple

import numpy as np

from . import compact_package as package
from . import daily_inverse as inverse
from . import daily_run, rooted_assess
from . import shared_assess as assess
from . import shared_data as data
from .compact_run import ENV, PARAMS, compile_checked, execute
from .compact_run import audit as physical_audit
from .delivery_capture import sha, verify
from .fit_horizon import write
from .fit_water import identity, scripts
from .memory_inputs import runtime

DAYS = 1095
STEPS = (1e-3, 1e-4, 1e-6)
LIMIT_MIB = 2560
SOURCES = tuple(dict.fromkeys(rooted_assess.Rooted.sources + ("daily_inverse", "shared_gradient")))


class Probe(NamedTuple):
    values: object
    emitted: object
    supply: object
    assimilation: object
    roots: object
    allocation: object
    zero: object
    min_logit: object


class Daily:
    name = assess.Daily.name
    sources = assess.Daily.sources

    @staticmethod
    def load_fit(folder, step):
        from .daily_fit import load_fit

        return load_fit(folder, step)

    @staticmethod
    def module():
        from . import daily_reduced

        return daily_reduced


class Rooted:
    name = rooted_assess.Rooted.name
    sources = rooted_assess.Rooted.sources

    @staticmethod
    def load_fit(folder, step):
        from .rooted_boundary import load_fit

        return load_fit(folder, step)

    @staticmethod
    def module():
        from . import rooted_model

        return rooted_model


def signature(values):
    import jax

    leaves, tree = jax.tree.flatten(values)
    return str(tree), tuple(
        (np.shape(x), np.dtype(x.dtype if hasattr(x, "dtype") else np.asarray(x).dtype).str) for x in leaves
    )


class Cache:
    """Only executable shapes are cached: current site arrays are arguments."""

    def __init__(self, proc):
        self.proc = proc
        self.items = {}

    def check_memory(self):
        peak = self.proc.memory_info().peak_wset / 2**20
        verify(peak < LIMIT_MIB, f"memory limit {peak:.1f} MiB")
        return peak

    def build(self, key, fn, *args):
        k = (key, signature(args))
        if k not in self.items:
            exe, timing = compile_checked(fn, *args)
            self.items[k] = exe
            self.check_memory()
            return exe, dict(reused=False, **timing)
        return self.items[k], dict(reused=True)

    def call(self, exe, *args):
        result, timing = execute(exe, *args)
        self.check_memory()
        return result, timing


def compare_forward(actual, reference):
    """Compare every recorded daily field to the same shared forecast prefix."""
    verify(set(actual) == set(reference), "forecast field names")
    max_gap, exact = 0.0, True
    for name, x in actual.items():
        x = np.asarray(x)
        y = np.asarray(reference[name])[: len(x)]
        verify(x.shape == y.shape and x.dtype == y.dtype, f"forecast shape {name}")
        verify(np.isfinite(x).all() and np.isfinite(y).all(), f"forecast finite {name}")
        exact &= np.array_equal(x, y)
        if x.dtype.kind in "biu":
            np.testing.assert_array_equal(x, y)
        else:
            np.testing.assert_allclose(x, y, atol=1e-9, rtol=1e-10)
            max_gap = max(max_gap, float(np.max(np.abs(x - y), initial=0.0)))
    return dict(exact=bool(exact), max_absolute=max_gap, fields=len(actual))


def events(base, changed):
    result = {}
    for name in ("emitted", "supply", "assimilation", "roots", "allocation", "zero"):
        x, y = np.asarray(getattr(base, name)), np.asarray(getattr(changed, name))
        verify(x.shape == y.shape and x.ndim >= 1, f"branch {name}")
        delta = x != y
        days = delta.reshape((len(delta), -1)).any(axis=1)
        result[name] = dict(
            changes=int(delta.sum()),
            days=int(days.sum()),
            first_day=int(np.flatnonzero(days)[0] + 1) if days.any() else None,
        )
    result["observed_fixed"] = all(v["changes"] == 0 for v in result.values())
    return result


def fd_agreement(jac, finite, sigma):
    """Original AD/FD thresholds, expressed in normalized observation units."""
    j, f = np.asarray(jac) / sigma[:, None], np.asarray(finite) / sigma[None, :, None]
    scaled = abs(f - j[None]) / (1e-6 + 1e-4 * np.maximum(abs(f), abs(j[None])))
    valid = np.isfinite(scaled)
    misses = [
        [int(np.sum(scaled[s, :, a] > 1)) if valid[s, :, a].all() else None for a in range(4)] for s in range(len(f))
    ]
    maxima = [
        [float(np.max(scaled[s, :, a])) if valid[s, :, a].all() else None for a in range(4)] for s in range(len(f))
    ]
    passing = np.any(valid & (scaled <= 1), axis=0)
    return dict(
        fd_misses=misses,
        fd_max_scaled=maxima,
        fd_missing=int((~valid).sum()),
        each_entry_any_step=bool(passing.all()),
    )


def agreement(jac, reverse, finite, sigma, cotangent):
    dot = np.asarray(jac).T @ cotangent
    return dict(
        **fd_agreement(jac, finite, sigma),
        dot=dot.tolist(),
        reverse=np.asarray(reverse).tolist(),
        reverse_max_absolute=float(np.max(abs(dot - reverse))),
        reverse_ok=bool(np.allclose(dot, reverse, rtol=1e-8, atol=1e-9)),
    )


def fidelity(candidate, physical, sigma):
    """Full local Jacobian comparison; zero physical entries have no relative error."""
    x, y = np.asarray(candidate), np.asarray(physical)
    verify(x.shape == y.shape == (78, 4) and np.isfinite(x).all() and np.isfinite(y).all(), "JVP layout")
    delta = (x - y) / sigma[:, None]
    reference = y / sigma[:, None]
    norms = np.linalg.norm(reference, axis=0)
    return dict(
        normalized_relative_l2=[float(np.linalg.norm(delta[:, i]) / norms[i]) if norms[i] else None for i in range(4)],
        sign_disagreements=np.sum(np.sign(x) != np.sign(y), axis=0).tolist(),
        physical_nonzero=np.sum(y != 0, axis=0).tolist(),
        difference=(x - y).tolist(),
    )


def physical_forward(q, site, state, params, days):
    from .compact_model import integrate

    return integrate(site, state, q * params, days)


def physical_probe(q, site, state, params, days):
    import jax.numpy as jnp

    _, daily = physical_forward(q, site, state, params, days)
    return inverse.observe(daily.obs), jnp.column_stack(
        (
            daily.obs[:, 0] == 0,
            daily.ledger.water_available,
            daily.roots > 0,
            daily.carbon.limit_w < daily.carbon.limit_n,
        )
    )


def physical_events(base, changed):
    x, y = np.asarray(base), np.asarray(changed)
    verify(x.shape == y.shape and x.shape[1] == 14, "physical branch layout")
    mask = x != y
    return dict(
        zero_days=int(mask[:, 0].sum()),
        supplied_count_days=int(mask[:, 1].sum()),
        root_support_days=int(mask[:, 2:-1].any(axis=1).sum()),
        allocation_days=int(mask[:, -1].sum()),
    )


def model_functions(backend):
    import jax
    import jax.numpy as jnp

    module = backend.module()

    def prepare(p, norm, column, days):
        return module.begin(p, column), module.encode(p, norm, days)

    def forward(q, site, initial, params, encoded, p, norm):
        return module.scan(site, initial, q * params, encoded, p, norm)

    def observe(q, *values, remat=False):
        site, initial, params, encoded, p, norm = values
        return inverse.observe(module.scan(site, initial, q * params, encoded, p, norm, remat=remat)[1].obs)

    def matrix(q, *values):
        def one(direction):
            return jax.jvp(lambda z: observe(z, *values), (q,), (direction,))

        return jax.vmap(one, out_axes=(None, 1))(jnp.eye(4))

    def reverse(q, weights, *values):
        return jax.value_and_grad(lambda z: jnp.vdot(weights, observe(z, *values, remat=True)))(q)

    def probe(q, site, initial, params, encoded, p, norm):
        _, (daily, pred, canopy) = module.scan(site, initial, q * params, encoded, p, norm, trace=True)
        inlet = jnp.concatenate((jnp.atleast_1d(initial.humrel), pred.end.humrel.reshape(-1)[:-1])).reshape((-1, 48))
        supply = (inlet > 1e-8) & (encoded.air.swdown > 1e-8)
        return Probe(
            inverse.observe(daily.obs),
            pred.logit > 0,
            supply,
            canopy.assimilate,
            pred.roots > 0,
            daily.carbon.limit_w < daily.carbon.limit_n,
            daily.obs[:, 0] == 0,
            jnp.min(jnp.abs(pred.logit)),
        )

    return prepare, forward, matrix, reverse, probe


def reference_report(folder, site, case, roster, identity_record):
    raw = (folder / "run.json").read_bytes()
    record = json.loads(raw)
    receipt = json.loads((folder / "complete.json").read_bytes())
    verify(receipt["run"] == sha(raw) and record["complete"] and record["mode"] == "physical", "physical report")
    verify(record["roster"] == roster and record["physics"] == identity_record["physics"], "physical roster")
    verify(record["runtime"]["source_sha256"] == identity_record["runtime"]["source_sha256"], "physical runtime")
    verify(record["source"] == scripts(SOURCES) and record["days"] == DAYS, "physical source")
    entry = record["sites"][site]
    verify(
        entry["status"] in ("ok", "partial") and "jacobian" in entry and entry["case"] == case.origin["case"],
        "physical case",
    )
    np.testing.assert_array_equal(entry["parameters"], case.params)
    package.checked(folder / site / "base.npz", entry["daily"])
    sigma = np.asarray(entry["sigma"])
    verify(sigma.shape == (78,) and np.isfinite(sigma).all() and np.all(sigma > 0), "physical scales")
    return entry, sha(raw)


def run(args, backend=None):
    start, cpu = perf_counter(), process_time()
    proc, ident = runtime(args)
    import jax

    verify(
        all(os.getenv(k) == "1" for k in ("PJRT_NPROC", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")),
        "single thread",
    )
    verify(len(set(args.sites)) == len(args.sites) and args.sites and args.prefix > 0, "sites")
    roster = data.roster(args.panel, "train", args.prefix)
    rows = {r["site"]: r for r in roster["rows"]}
    verify(all(s in rows for s in args.sites), "site outside training prefix")
    record = dict(
        **identity(args),
        runtime=ident,
        mode=args.mode,
        roster=roster,
        sites={},
        source=scripts(SOURCES),
        days=DAYS,
        steps=list(STEPS),
        parameter_axes=PARAMS,
        environment={k: os.getenv(k) for k in ENV},
    )
    is_physical = args.mode == "physical"
    if is_physical:
        verify(args.fit is None and args.forecast is None and args.physical is None, "physical options")
    else:
        verify(args.fit is not None and args.forecast is not None and args.physical is not None, "model inputs")
        backend = backend or {"daily": Daily, "rooted": Rooted}[args.mode]
        ck = assess.provenance(args.fit, args.step, roster)
        p, norm, loaded = backend.load_fit(args.fit, ck["step"])
        verify(loaded == ck, "checkpoint provenance")
        key = assess.fingerprint(backend.name, ck, record["physics"], scripts(backend.sources))
        forecast_raw = (args.forecast / "run.json").read_bytes()
        forecast = json.loads(forecast_raw)
        receipt = json.loads((args.forecast / "complete.json").read_bytes())
        verify(
            receipt["run"] == sha(forecast_raw) and forecast["candidate"] == key and forecast["roster"] == roster,
            "shared forecast provenance",
        )
        functions = model_functions(backend)
    if not is_physical:
        record.update(candidate=key, forecast_report=sha(forecast_raw), physical_path=str(args.physical.resolve()))
    args.output.mkdir(parents=True, exist_ok=False)
    cache = Cache(proc)

    def save():
        record.update(cpu_s=process_time() - cpu, wall_s=perf_counter() - start, peak_mib=cache.check_memory())
        write(args.output / "run.json", record)

    save()
    q = np.ones(4, dtype=np.float64)
    for site in args.sites:
        row = rows[site]
        if row["status"] != "admitted":
            record["sites"][site] = dict(status="physical_" + row["status"], reason=row["reason"])
            save()
            continue
        entry = dict(status="running", builds={}, timings={})
        record["sites"][site] = entry
        dest = args.output / site
        dest.mkdir()
        try:
            case = data.load_case(args.panel, ident, record["physics"], row, count=DAYS)
            entry.update(
                case=case.origin["case"],
                initial=case.origin["initial"],
                weather=case.origin["weather"],
                parameters=case.params.tolist(),
                label_report=row["report"],
                base_label=row["arms"]["base"],
            )
            if is_physical:
                values = jax.block_until_ready(jax.device_put((case.site, case.state, case.params, case.days)))
                forward, entry["builds"]["forward"] = cache.build("physical-forward", physical_forward, q, *values)
                (end, daily), entry["timings"]["forward"] = cache.call(forward, q, *values)
                fields = package.flatten(daily)
                entry["audit"] = physical_audit(fields, case.state, end, 0, 1963)
                _, label = data.reference(args.panel, row, case, "base")
                np.testing.assert_allclose(fields["obs"], label["obs"], rtol=0, atol=1e-8)
                np.testing.assert_array_equal(fields["clock"], label["clock"])
                entry["baseline_label_max_abs"] = float(np.max(np.abs(fields["obs"] - label["obs"])))
                clean = np.asarray(inverse.observe(fields["obs"]))
                entry["sigma"] = inverse.normalize(clean).tolist()
                matrix, entry["builds"]["jvp"] = cache.build(
                    "physical-jvp", inverse.matrix(inverse.physical), q, *values
                )
                (obs, jac), entry["timings"]["jvp"] = cache.call(matrix, q, *values)
                np.testing.assert_allclose(obs, clean, rtol=1e-10, atol=1e-9)
                verify(np.isfinite(jac).all(), "nonfinite physical JVP")
                entry["jacobian"] = np.asarray(jac).tolist()
                entry["observations"] = clean.tolist()
                entry["daily"] = package.save_npz(dest / "base.npz", fields)
                save()
                print(site, "physical JVP ready", flush=True)
                probe, entry["builds"]["probe"] = cache.build("physical-probe", physical_probe, q, *values)
                (base, branches), entry["timings"]["probe"] = cache.call(probe, q, *values)
                fd, changes, failures = [], [], []
                for h in STEPS:
                    axes = []
                    for axis in range(4):
                        direction = np.eye(4)[axis] * h
                        pairs, event_pair = [], []
                        for sign in (-1, 1):
                            try:
                                (y, flags), elapsed = cache.call(probe, q + sign * direction, *values)
                                pairs.append(np.asarray(y))
                                event_pair.append(
                                    dict(sign=sign, events=physical_events(branches, flags), timing=elapsed)
                                )
                            except Exception as exc:
                                cache.check_memory()
                                reason = f"{type(exc).__name__}: {exc}"
                                pairs.append(None)
                                event_pair.append(dict(sign=sign, reason=reason))
                                failures.append(dict(step=h, axis=PARAMS[axis], sign=sign, reason=reason))
                        axes.append(
                            (pairs[1] - pairs[0]) / (2 * h)
                            if all(p is not None for p in pairs)
                            else np.full(78, np.nan)
                        )
                        changes.append(dict(step=h, axis=PARAMS[axis], pair=event_pair))
                        entry["branch_changes"] = changes
                        entry["fd_failures"] = failures
                        save()
                    fd.append(np.stack(axes, axis=1))
                    print(site, "physical finite differences", h, flush=True)
                arr = np.asarray(fd)
                entry.update(
                    fd=np.where(np.isfinite(arr), arr, None).tolist(),
                    branch_changes=changes,
                    fd_agreement=fd_agreement(np.asarray(jac), arr, np.asarray(entry["sigma"])),
                )
            else:
                physical, digest = reference_report(args.physical, site, case, roster, record)
                sigma = np.asarray(physical["sigma"])
                cotangent = np.linspace(0.5, 1.5, 78) / (78 * sigma)
                entry.update(physical_report=digest, sigma=sigma.tolist(), cotangent=cotangent.tolist())
                prepare, forward_fn, matrix_fn, reverse_fn, probe_fn = functions
                prepare_args = jax.block_until_ready(jax.device_put((p, norm, case.state, case.days)))
                prep, entry["builds"]["weather"] = cache.build("weather", prepare, *prepare_args)
                (initial, encoded), entry["timings"]["weather"] = cache.call(prep, *prepare_args)
                values = jax.block_until_ready(jax.device_put((case.site, initial, case.params, encoded, p, norm)))
                run_forward, entry["builds"]["forward"] = cache.build("model-forward", forward_fn, q, *values)
                (end, daily), entry["timings"]["forward"] = cache.call(run_forward, q, *values)
                fields = package.flatten(daily)
                entry["audit"] = daily_run.audit(fields, initial, end)
                entry["nonnegative_living"] = bool(
                    np.all(fields["carbon.valid"]) and np.all(fields["carbon.live_carbon"] >= 0)
                )
                forecast_entry = forecast["sites"][site]["arms"]["base"]
                verify(forecast_entry["status"] == "ok", "forecast unavailable")
                saved = package.read_npz(args.forecast / site / "base.npz", forecast_entry["daily"])
                entry["forecast_alignment"] = compare_forward(fields, saved)
                entry["daily"] = package.save_npz(dest / "base.npz", fields)
                matrix, entry["builds"]["jvp"] = cache.build("model-jvp", matrix_fn, q, *values)
                (obs, jac), entry["timings"]["jvp"] = cache.call(matrix, q, *values)
                np.testing.assert_allclose(obs, inverse.observe(fields["obs"]), rtol=1e-10, atol=1e-9)
                verify(np.isfinite(jac).all(), "nonfinite model JVP")
                entry.update(
                    observations=np.asarray(obs).tolist(),
                    jacobian=np.asarray(jac).tolist(),
                    physical_fidelity=fidelity(jac, physical["jacobian"], sigma),
                )
                save()
                reverse, entry["builds"]["vjp"] = cache.build("model-vjp", reverse_fn, q, cotangent, *values)
                (scalar, grad), entry["timings"]["vjp"] = cache.call(reverse, q, cotangent, *values)
                np.testing.assert_allclose(scalar, np.dot(cotangent, obs), rtol=1e-10, atol=1e-9)
                verify(np.isfinite(grad).all(), "nonfinite model VJP")
                entry["vjp"] = np.asarray(grad).tolist()
                save()
                print(site, args.mode, "JVP and VJP ready", flush=True)
                probe, entry["builds"]["probe"] = cache.build("model-probe", probe_fn, q, *values)
                baseline, entry["timings"]["probe"] = cache.call(probe, q, *values)
                np.testing.assert_array_equal(np.asarray(baseline.supply).sum(axis=1), fields["supplied"])
                np.testing.assert_allclose(baseline.values, obs, rtol=1e-10, atol=1e-9)
                fd, changes, masks, failures = [], [], {}, []
                for name in ("emitted", "supply", "assimilation", "roots", "allocation", "zero"):
                    masks["base." + name] = np.asarray(getattr(baseline, name))
                for h in STEPS:
                    axes = []
                    for axis in range(4):
                        direction = np.eye(4)[axis] * h
                        pairs, event_pair = [], []
                        for sign in (-1, 1):
                            try:
                                item, elapsed = cache.call(probe, q + sign * direction, *values)
                                pairs.append(np.asarray(item.values))
                                ev = events(baseline, item)
                                event_pair.append(dict(sign=sign, events=ev, timing=elapsed))
                                for name in ("emitted", "supply", "assimilation", "roots", "allocation", "zero"):
                                    masks[f"{h}.{axis}.{sign}.{name}"] = np.asarray(getattr(item, name))
                            except Exception as exc:
                                cache.check_memory()
                                reason = f"{type(exc).__name__}: {exc}"
                                pairs.append(None)
                                event_pair.append(dict(sign=sign, reason=reason))
                                failures.append(dict(step=h, axis=PARAMS[axis], sign=sign, reason=reason))
                        axes.append(
                            (pairs[1] - pairs[0]) / (2 * h)
                            if all(p is not None for p in pairs)
                            else np.full(78, np.nan)
                        )
                        changes.append(dict(step=h, axis=PARAMS[axis], pair=event_pair))
                        entry["branch_changes"] = changes
                        entry["fd_failures"] = failures
                        save()
                    fd.append(np.stack(axes, axis=1))
                    print(site, args.mode, "finite differences", h, flush=True)
                jac, grad, fd = np.asarray(jac), np.asarray(grad), np.asarray(fd)
                entry.update(
                    observations=np.asarray(obs).tolist(),
                    jacobian=jac.tolist(),
                    vjp=grad.tolist(),
                    fd=np.where(np.isfinite(fd), fd, None).tolist(),
                    branch_changes=changes,
                    baseline_min_abs_logit=float(baseline.min_logit),
                    baseline_zero_days=int(np.sum(baseline.zero)),
                    baseline_supply_intervals=int(np.sum(baseline.supply)),
                    branch_archive=package.save_npz(dest / "branches.npz", masks),
                    agreement=agreement(jac, grad, fd, sigma, cotangent),
                    physical_fidelity=fidelity(jac, physical["jacobian"], sigma),
                )
            entry["status"] = "partial" if failures else "ok"
        except Exception as exc:
            entry.update(status="failed", reason=f"{type(exc).__name__}: {exc}")
        save()
        print(site, entry["status"], entry.get("reason", ""), flush=True)
    verify(record["source"] == scripts(SOURCES), "source changed")
    record["complete"] = True
    save()
    write(args.output / "complete.json", dict(run=sha((args.output / "run.json").read_bytes()), group="train"))
    return record


def options():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "cache", "panel", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--mode", choices=("physical", "daily", "rooted"), required=True)
    parser.add_argument("--prefix", type=int, required=True)
    parser.add_argument("--sites", nargs="+", required=True)
    parser.add_argument("--fit", type=Path)
    parser.add_argument("--step", type=int)
    parser.add_argument("--forecast", type=Path)
    parser.add_argument("--physical", type=Path)
    parser.add_argument("--cpu", type=int, default=16)
    return parser.parse_args()


if __name__ == "__main__":
    run(options())
