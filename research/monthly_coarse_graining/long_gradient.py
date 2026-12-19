"""Continuous 48-year parameter gradients for a frozen training-only daily model."""

import argparse
import gc
import os
import traceback
from pathlib import Path
from time import perf_counter, process_time
from typing import NamedTuple

import numpy as np

from . import compact_package as package
from . import daily_inverse as inverse
from . import daily_run, long_panel, long_shared, shared_gradient
from .compact_run import ENV, PARAMS, compile_checked, execute
from .delivery_capture import sha, verify
from .fit_water import identity, scripts
from .memory_inputs import runtime

SITES = ("021.0-111.0", "189.0-093.0", "313.0-079.0")
YEARS = 48
DAYS = YEARS * 365
BLOCK = 6 * 365
STEPS = (1e-4, 1e-6)
LIMIT_MIB = 2560
SOURCES = ("long_gradient", "long_panel", "long_shared", "shared_gradient", "daily_inverse")


class Probe(NamedTuple):
    values: object
    emitted: object
    supply: object
    assimilation: object
    roots: object
    allocation: object
    zero: object
    min_logit: object
    maintenance: object
    negative: object
    layer_wet: object


def blocks(tree, n, block):
    import jax

    verify(n > 0 and block > 0 and n % block == 0, "incomplete six-year block")
    return jax.tree.map(lambda a: a.reshape((n // block, block, *a.shape[1:])), tree)


def flatten_blocks(tree):
    import jax

    return jax.tree.map(lambda a: a.reshape((-1, *a.shape[2:])), tree)


def trajectory(module, q, site, initial, params, encoded, p, norm, mode):
    """Nested rematerialized scans, with the complete differentiable carry."""
    import jax
    import jax.numpy as jnp

    physical = q * params

    def advance(state, part):
        if mode == "probe":
            end, (daily, pred, canopy) = module.scan(site, state, physical, part, p, norm, trace=True, remat=True)
            inlet = jnp.concatenate((jnp.atleast_1d(state.humrel), pred.end.humrel.reshape(-1)[:-1])).reshape((-1, 48))
            wet = getattr(pred, "wet", None)
            layer_wet = wet > 0 if wet is not None else jnp.zeros((len(daily.obs), 1), dtype=bool)
            report = Probe(
                inverse.observe(daily.obs),
                pred.logit > 0,
                (inlet > 1e-8) & (part.air.swdown > 1e-8),
                canopy.assimilate,
                pred.roots > 0,
                daily.carbon.limit_w < daily.carbon.limit_n,
                daily.obs[:, 0] == 0,
                jnp.min(jnp.abs(pred.logit)),
                daily.carbon.maintenance_uncut,
                daily.carbon.negative_half_hours,
                layer_wet,
            )
        else:
            end, daily = module.scan(site, state, physical, part, p, norm, remat=True)
            report = daily if mode == "daily" else inverse.observe(daily.obs)
        return end, report

    end, reports = jax.lax.scan(jax.checkpoint(advance), initial, encoded)
    if mode == "probe":
        result = {
            name: getattr(reports, name).reshape((-1, *getattr(reports, name).shape[2:]))
            for name in reports._fields
            if name != "min_logit"
        }
        return Probe(**result, min_logit=jnp.min(reports.min_logit))
    if mode == "daily":
        return end, flatten_blocks(reports)
    return reports.reshape(-1)


def model_functions(module):
    import jax
    import jax.numpy as jnp

    def forward(q, *values):
        return trajectory(module, q, *values, "daily")

    def observe(q, *values):
        return trajectory(module, q, *values, "observe")

    def matrix(q, *values):
        # Four directions in one synchronized call, evaluated serially to keep
        # the residual workspace bounded; no truncation of the time derivative.
        def direction(v):
            return jax.jvp(lambda z: observe(z, *values), (q,), (v,))

        primal, derivative = jax.lax.map(direction, jnp.eye(4, dtype=q.dtype))
        return primal, derivative.T

    def reverse(q, cotangent, *values):
        return jax.value_and_grad(lambda z: jnp.vdot(cotangent, observe(z, *values)))(q)

    def probe(q, *values):
        return trajectory(module, q, *values, "probe")

    return forward, matrix, reverse, probe


def gate_events(base, changed):
    details = shared_gradient.events(base, changed)
    for name in ("maintenance", "negative", "layer_wet"):
        a, b = np.asarray(getattr(base, name)), np.asarray(getattr(changed, name))
        verify(a.shape == b.shape and a.ndim >= 1, "gate shape " + name)
        delta = a != b
        changed_days = delta.reshape((len(delta), -1)).any(axis=1)
        details[name] = dict(
            changes=int(delta.sum()),
            days=int(changed_days.sum()),
            first_day=int(np.flatnonzero(changed_days)[0] + 1) if changed_days.any() else None,
        )
    dates = [v["first_day"] for v in details.values() if isinstance(v, dict) and v["first_day"] is not None]
    details["observed_fixed"] = not dates
    details["first_day"] = min(dates) if dates else None
    return details


def pair_diagnostics(jac, finite, sigma, changes):
    """Separate FD pairs with observed gates fixed and the pre-crossing years."""
    stable = np.asarray(finite).copy()
    for row in changes:
        i, j = STEPS.index(row["step"]), PARAMS.index(row["axis"])
        sides = row["pair"]
        success = all("events" in side for side in sides)
        first = min(
            (
                side["events"]["first_day"]
                for side in sides
                if "events" in side and side["events"]["first_day"] is not None
            ),
            default=None,
        )
        fixed = success and all(side["events"]["observed_fixed"] for side in sides)
        row.update(
            status="failed" if not success else ("fixed_observed_gates" if fixed else "crossed_observed_gate"),
            first_changed_day=first,
        )
        if not fixed:
            stable[i, :, j] = np.nan
        n = len(sigma) if first is None else min(len(sigma), ((first - 1) // 365) * 26)
        if success and n:
            a = jac[:n, j] / sigma[:n]
            b = finite[i, :n, j] / sigma[:n]
            scaled = abs(a - b) / (1e-6 + 1e-4 * np.maximum(abs(a), abs(b)))
            row["before_first_changed_year"] = dict(
                entries=n, misses=int((scaled > 1).sum()), max_scaled=float(np.max(scaled))
            )
        else:
            row["before_first_changed_year"] = dict(entries=0, misses=0, max_scaled=None)
    return shared_gradient.fd_agreement(jac, stable, sigma)


def state_match(a, b):
    """Full terminal carry comparison, including the discrete clock and flags."""
    x, y = package.flatten(dict(state=a)), package.flatten(dict(state=b))
    verify(set(x) == set(y), "terminal carry schema")
    max_gap, exact = 0.0, True
    for name, v in x.items():
        w = y[name]
        verify(v.shape == w.shape and v.dtype == w.dtype, "terminal carry " + name)
        exact &= np.array_equal(v, w)
        if v.dtype.kind in "biu":
            np.testing.assert_array_equal(v, w)
        else:
            np.testing.assert_allclose(v, w, rtol=1e-10, atol=1e-9)
            max_gap = max(max_gap, float(np.max(np.abs(v - w), initial=0.0)))
    return dict(fields=len(x), exact=bool(exact), max_absolute=max_gap)


class Budget:
    """Check measured process memory and record each distinct executable cost."""

    def __init__(self, proc):
        self.proc = proc

    def peak(self):
        return self.proc.memory_info().peak_wset / 2**20

    def check(self):
        verify(self.peak() < LIMIT_MIB, f"memory limit: {self.peak():.1f} MiB")

    def compile(self, fn, entry, name, *args):
        executable, timing = compile_checked(fn, *args)
        entry["builds"][name] = timing
        self.check()
        verify(timing["temp_bytes"] < LIMIT_MIB * 2**20, f"temporary allocation limit: {name}")
        return executable

    def call(self, executable, *args):
        result, elapsed = execute(executable, *args)
        self.check()
        return result, elapsed


def encode_weather(module, predictor, case, budget, entry):
    import jax
    import jax.numpy as jnp

    start, cpu = perf_counter(), process_time()
    p, norm = predictor.p, predictor.norm
    initial = jax.block_until_ready(module.begin(p, case.state))
    parts = []
    timings = []
    executable = None
    for i in range(0, DAYS, BLOCK):
        part = jax.block_until_ready(jax.device_put(jax.tree.map(lambda a: a[i : i + BLOCK], case.days)))
        if executable is None:
            executable = budget.compile(module.encode, entry, "weather", p, norm, part)
        encoded, elapsed = budget.call(executable, p, norm, part)
        parts.append(encoded)
        timings.append(elapsed)
    encoded = jax.block_until_ready(jax.tree.map(lambda *a: jnp.stack(a), *parts))
    budget.check()
    entry["timings"]["weather"] = dict(segments=timings, cpu_s=process_time() - cpu, wall_s=perf_counter() - start)
    return initial, encoded


def release(executable):
    import jax

    del executable
    jax.clear_caches()
    gc.collect()


def probe_data(probe):
    return {name: np.asarray(getattr(probe, name)) for name in probe._fields}


def evaluate(args, site, predictor, training_row, ident, budget, entry, save, dest):
    import jax

    module = shared_gradient.Daily.module() if predictor.name == "daily" else shared_gradient.Rooted.module()
    q = np.ones(4, dtype=np.float64)
    entry["stage"] = "physical_admission"
    save()
    case, target, physical = long_shared.verify_and_load(args, site, YEARS, ident)
    truth = np.asarray(target["obs"])
    clock = np.asarray(target["clock"])
    sigma = inverse.normalize(inverse.observe(truth))
    verify(sigma.shape == (YEARS * 26,) and np.all(sigma > 0) and np.isfinite(sigma).all(), "scales")
    verify(np.asarray(case.params).shape == (4,) and np.all(np.asarray(case.params) > 0), "physical scales")
    cotangent = np.linspace(0.5, 1.5, len(sigma)) / (len(sigma) * sigma)
    del target
    entry.update(
        case=case.origin,
        baseline_parameters=case.params.tolist(),
        physical=physical,
        sigma=sigma.tolist(),
        cotangent=cotangent.tolist(),
    )
    budget.check()
    save()

    entry["stage"] = "independent_forward"
    save()
    end_public, public, audit = predictor(case, case.params)
    entry["timings"]["independent_forward"] = audit
    np.testing.assert_array_equal(public["clock"], clock)
    verify(int(end_public.clock) == clock[-1], "independent terminal clock")
    base = training_row["arms"]["base"]
    verify(base["status"] == "ok" and np.array_equal(base["parameters"], case.params), "saved training baseline")
    saved = long_panel.read_checked(args.training / site / "base.npz", base["daily"])
    entry["training_prefix"] = long_shared.prefix_compare(saved, public)
    verify(entry["training_prefix"]["pass_all"], "independent training prefix")
    del saved
    predictor.cache.clear()
    jax.clear_caches()
    gc.collect()
    budget.check()
    save()

    entry["stage"] = "weather"
    save()
    initial, encoded = encode_weather(module, predictor, case, budget, entry)
    values = jax.block_until_ready(
        jax.device_put((case.site, initial, case.params, encoded, predictor.p, predictor.norm))
    )
    verify(encoded.end_clock.shape == (YEARS // 6, BLOCK), "weather chunk layout")
    forward, matrix, reverse, probe = model_functions(module)
    save()

    entry["stage"] = "segmented_forward"
    save()
    executable = budget.compile(forward, entry, "forward", q, *values)
    save()
    (end, daily), entry["timings"]["forward"] = budget.call(executable, q, *values)
    fields = package.flatten(daily)
    entry["forward_alignment"] = shared_gradient.compare_forward(fields, public)
    entry["terminal_alignment"] = state_match(end, end_public)
    np.testing.assert_array_equal(fields["clock"], clock)
    np.testing.assert_array_equal(fields["obs"][:, 0] == 0, public["obs"][:, 0] == 0)
    entry["audit"] = daily_run.audit(fields, initial, end)
    baseline = np.asarray(inverse.observe(fields["obs"]))
    entry["base_daily"] = package.save_npz(dest / "base.npz", fields)
    del public, end_public, daily, end
    release(executable)
    del executable
    save()

    entry["stage"] = "jvp"
    save()
    executable = budget.compile(matrix, entry, "jvp", q, *values)
    save()
    (primal, jacobian), entry["timings"]["jvp"] = budget.call(executable, q, *values)
    primal, jacobian = np.asarray(primal), np.asarray(jacobian)
    np.testing.assert_allclose(primal, np.broadcast_to(baseline, primal.shape), rtol=1e-10, atol=1e-9)
    verify(jacobian.shape == (len(sigma), 4) and np.isfinite(jacobian).all(), "nonfinite or incomplete JVP")
    entry["jacobian_condition"] = inverse.condition(jacobian / sigma[:, None])
    entry["jvp_norms"] = np.linalg.norm(jacobian / sigma[:, None], axis=0).tolist()
    entry["jvp"] = package.save_npz(
        dest / "jvp.npz",
        dict(observations=baseline, sigma=sigma, jacobian=jacobian, physical_jacobian=jacobian / case.params),
    )
    release(executable)
    del executable
    save()

    entry["stage"] = "vjp"
    save()
    executable = budget.compile(reverse, entry, "vjp", q, cotangent, *values)
    save()
    (scalar, grad), entry["timings"]["vjp"] = budget.call(executable, q, cotangent, *values)
    grad = np.asarray(grad)
    np.testing.assert_allclose(scalar, np.dot(cotangent, baseline), rtol=1e-10, atol=1e-9)
    verify(np.isfinite(grad).all(), "nonfinite VJP")
    dot = jacobian.T @ cotangent
    entry["vjp"] = dict(
        value=float(scalar),
        multiplier_gradient=grad.tolist(),
        physical_gradient=(grad / case.params).tolist(),
        jvp_contraction=dot.tolist(),
        reverse_ok=bool(np.allclose(dot, grad, rtol=1e-8, atol=1e-9)),
        max_absolute=float(np.max(np.abs(dot - grad))),
    )
    release(executable)
    del executable
    save()

    entry["stage"] = "finite_differences"
    save()
    executable = budget.compile(probe, entry, "probe", q, *values)
    save()
    ref, entry["timings"]["probe_baseline"] = budget.call(executable, q, *values)
    np.testing.assert_allclose(ref.values, baseline, rtol=1e-10, atol=1e-9)
    np.testing.assert_array_equal(np.asarray(ref.supply).sum(axis=1), fields["supplied"])
    np.testing.assert_array_equal(ref.zero, fields["obs"][:, 0] == 0)
    entry["baseline_probe"] = package.save_npz(dest / "branch-base.npz", probe_data(ref))
    finite = np.full((len(STEPS), len(sigma), len(PARAMS)), np.nan)
    changes, failures = [], []
    for i, h in enumerate(STEPS):
        for axis, name in enumerate(PARAMS):
            shift = np.eye(4)[axis] * h
            pair, estimates = [], []
            for sign in (-1, 1):
                start, cpu = perf_counter(), process_time()
                try:
                    result, timing = budget.call(executable, q + sign * shift, *values)
                    estimate = np.asarray(result.values)
                    verify(
                        estimate.shape == baseline.shape and np.isfinite(estimate).all(), "finite perturbed observation"
                    )
                    detail = gate_events(ref, result)
                    digest = package.save_npz(dest / f"fd-{h}-{axis}-{sign}.npz", probe_data(result))
                    pair.append(dict(sign=sign, events=detail, timing=timing, sha=digest))
                    estimates.append(estimate)
                    del result
                except Exception as exc:
                    reason = f"{type(exc).__name__}: {exc}"
                    failure = dict(step=h, axis=name, sign=sign, reason=reason)
                    failures.append(failure)
                    estimates.append(None)
                    pair.append(
                        dict(
                            sign=sign,
                            reason=reason,
                            timing=dict(cpu_s=process_time() - cpu, wall_s=perf_counter() - start),
                        )
                    )
                    entry["fd_failures"] = failures
                budget.check()
            if all(x is not None for x in estimates):
                finite[i, :, axis] = (estimates[1] - estimates[0]) / (2 * h)
            changes.append(dict(step=h, axis=name, pair=pair))
            entry.update(branch_changes=changes, fd_failures=failures)
            save()
            print(site, "FD", h, name, flush=True)
    fixed = pair_diagnostics(jacobian, finite, sigma, changes)
    entry.update(
        agreement=shared_gradient.agreement(jacobian, grad, finite, sigma, cotangent), fixed_gate_agreement=fixed
    )
    valid = np.isfinite(finite)
    entry["derivatives"] = package.save_npz(
        dest / "derivatives.npz",
        dict(
            observations=baseline,
            physical_target=truth,
            sigma=sigma,
            cotangent=cotangent,
            jacobian=jacobian,
            physical_jacobian=jacobian / case.params,
            vjp=grad,
            physical_vjp=grad / case.params,
            finite=np.where(valid, finite, 0),
            finite_valid=valid,
            physical_finite=np.where(valid, finite / case.params, 0),
        ),
    )
    entry["stage"] = "complete"
    entry["status"] = "ok" if not failures and entry["agreement"]["reverse_ok"] else "partial"
    release(executable)


def run(args):
    start, cpu = perf_counter(), process_time()
    verify(
        args.cpu == 16 and len(set(args.sites)) == len(args.sites) and set(args.sites) <= set(SITES), "CPU16 or sites"
    )
    os.environ.update(long_panel.ENV)
    proc, ident = runtime(args)
    verify(
        proc.cpu_affinity() == [16]
        and all(
            os.getenv(k) == "1" for k in ("PJRT_NPROC", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")
        ),
        "single CPU thread",
    )
    backend, ck, candidate, rows, train_sha = long_shared.fixed_training_candidate(args.fit, args.training)
    verify(backend.name in ("daily", "rooted"), "supported differentiable backend")
    roster = long_panel.read_json(args.training / "run.json")["roster"]
    verify(
        roster["group"] == "train"
        and roster["prefix"] is None
        and len(roster["rows"]) == 32
        and sum(row["status"] == "admitted" for row in roster["rows"]) == 29,
        "complete shared training cohort",
    )
    source = scripts(tuple(dict.fromkeys(backend.sources + SOURCES)))
    record = dict(
        **identity(args),
        runtime=ident,
        candidate=candidate,
        source=source,
        sites={},
        fixed_sites=list(long_panel.SITES),
        requested=list(args.sites),
        days=DAYS,
        block=BLOCK,
        steps=list(STEPS),
        parameter_axes=PARAMS,
        training_report=train_sha,
        physical_manifest=long_panel.file_sha(args.physical / "manifest.json"),
        environment={k: os.getenv(k) for k in ENV},
    )
    verify(record["physics"] == long_panel.PHYSICS, "physics tree changed")
    budget = Budget(proc)
    for site in long_panel.SITES:
        years, physics = long_shared.fixed_physics(args.physical, site)
        verify(years == YEARS if site in SITES else years is None, "fixed 48-year denominator changed")
        status = "physical_failed" if years is None else ("pending" if site in args.sites else "not_requested")
        record["sites"][site] = dict(status=status, physical_admission=physics)
    args.output.mkdir(parents=True, exist_ok=False)

    def save():
        record.update(wall_s=perf_counter() - start, cpu_s=process_time() - cpu, peak_mib=budget.peak())
        long_panel.save_json(args.output / "run.json", record)

    save()
    predictor = backend(args.fit, ck)
    for site in args.sites:
        entry = record["sites"][site]
        entry.update(status="running", builds={}, timings={})
        dest = args.output / site
        dest.mkdir()
        try:
            evaluate(args, site, predictor, rows[site], ident, budget, entry, save, dest)
        except Exception as exc:
            entry.update(status="failed", reason=f"{type(exc).__name__}: {exc}", traceback=traceback.format_exc())
        save()
        print(site, entry["status"], entry.get("reason", ""), flush=True)
        if budget.peak() >= LIMIT_MIB:
            break
    for entry in record["sites"].values():
        if entry["status"] == "pending":
            entry["status"] = "not_run_memory_limit"
    verify(source == scripts(tuple(dict.fromkeys(backend.sources + SOURCES))), "evaluation source changed")
    verify(
        train_sha == long_panel.file_sha(args.training / "run.json")
        and ck["report"] == long_panel.file_sha(args.fit / "run.json"),
        "candidate changed",
    )
    verify(
        record["physical_manifest"] == long_panel.file_sha(args.physical / "manifest.json"), "physical manifest changed"
    )
    record["summary"] = dict(
        planned=4,
        physical_admitted=3,
        requested=len(args.sites),
        statuses={site: row["status"] for site, row in record["sites"].items()},
    )
    save()
    long_panel.save_json(
        args.output / "complete.json", dict(run=sha((args.output / "run.json").read_bytes()), group="train")
    )


def options():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "panel", "physical", "fit", "training", "output", "cache"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--sites", nargs="+", choices=SITES, default=(SITES[0],))
    parser.add_argument("--cpu", type=int, default=16)
    return parser.parse_args()


if __name__ == "__main__":
    run(options())
