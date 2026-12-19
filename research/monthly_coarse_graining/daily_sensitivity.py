"""Physical-parameter sensitivity of a cached daily recurrent PFT14 trajectory."""

import argparse
from pathlib import Path
from time import perf_counter, process_time
from typing import NamedTuple

import numpy as np

from . import compact_package as package
from . import compact_sensitivity as physical
from .compact_audit import read_json
from .compact_audit import sha as file_sha
from .compact_run import OBS, PARAMS, compile_checked, execute, interval
from .delivery_capture import verify
from .fit_horizon import write
from .fit_water import identity, scripts
from .memory_inputs import runtime

LIMIT_MIB = 2048
PREFIX = 101
DAYS = 1095
STEPS = (1e-4, 1e-6)
VCMAX = (0.9, 1.0, 1.1)
SCALE = physical.SCALE
SCORES = physical.SCORES


class Probe(NamedTuple):
    features: object
    first: object
    prefix_zeros: object
    flags: object
    emitted_gate: object
    supply: object
    assimilation: object
    min_abs_logit: object


def prepare(p, norm, column, days):
    from .daily_reduced import begin, encode

    return begin(p, column), encode(p, norm, days)


def public(q, site, column, params, days, p, norm):
    from .daily_reduced import integrate

    return integrate(site, column, q * params, days, p, norm)


def cached(q, site, initial, params, encoded, p, norm, *, trace=False, remat=False):
    from .daily_reduced import scan

    return scan(site, initial, q * params, encoded, p, norm, trace=trace, remat=remat)


def projection(q, *values, remat=False):
    import jax.numpy as jnp

    _, daily = cached(q, *values, remat=remat)
    scores = physical.features(daily.obs)
    return jnp.asarray(SCALE) @ scores, scores


def jacobian(q, *values):
    import jax
    import jax.numpy as jnp

    def one(direction):
        return jax.jvp(lambda z: projection(z, *values), (q,), (direction,))

    return jax.vmap(one, out_axes=(None, 0))(jnp.eye(4))


def probe(q, site, initial, params, encoded, p, norm):
    import jax.numpy as jnp

    _, (daily, predicted, canopy) = cached(q, site, initial, params, encoded, p, norm, trace=True)
    obs = daily.obs
    entry = jnp.concatenate((jnp.atleast_1d(initial.humrel), predicted.end.humrel.reshape(-1)[:-1]))
    supply = (entry.reshape(-1, 48) > 1e-8) & (encoded.air.swdown > 1e-8)
    flags = jnp.column_stack(
        (obs[:, 0] == 0, daily.supplied, predicted.roots > 0, daily.carbon.limit_w < daily.carbon.limit_n)
    )
    first = obs[:PREFIX]
    return Probe(
        physical.features(obs),
        first.sum(0),
        jnp.sum(first[:, 0] == 0),
        flags,
        predicted.logit > 0,
        supply,
        canopy.assimilate,
        jnp.min(jnp.abs(predicted.logit)),
    )


def compare_arrays(a, b):
    """Absolute+relative gate used for forward/AD scalar and observable consistency."""
    import jax

    verify(jax.tree.structure(a) == jax.tree.structure(b), "forward layout")
    max_gap, exact = 0.0, True
    for x, y in zip(jax.tree.leaves(a), jax.tree.leaves(b), strict=True):
        verify(x.shape == y.shape and x.dtype == y.dtype, "forward field shape or dtype")
        verify(np.isfinite(x).all() and np.isfinite(y).all(), "nonfinite forward")
        exact &= np.array_equal(x, y)
        if x.dtype.kind in "biu":
            np.testing.assert_array_equal(x, y)
        else:
            np.testing.assert_allclose(x, y, atol=1e-9, rtol=1e-10)
            max_gap = max(max_gap, float(np.abs(x - y).max(initial=0)))
    return dict(exact=bool(exact), max_float_gap=max_gap)


def branch_events(base, changed):
    result = physical.events(base.flags, changed.flags)
    for field in ("emitted_gate", "supply", "assimilation"):
        delta = getattr(base, field) != getattr(changed, field)
        rows = np.flatnonzero(delta.any(axis=1))
        locations = np.argwhere(delta)
        result[field] = dict(
            intervals=int(delta.sum()),
            days=int(len(rows)),
            first_day=int(rows[0] + 1) if len(rows) else None,
            first_half_hour=int(locations[0, 1] + 1) if len(locations) else None,
        )
    return result


def validate_probe(x):
    n = len(x.flags)
    verify(x.flags.shape == (n, 14) and n >= PREFIX, "daily branch flags")
    for field in ("emitted_gate", "supply", "assimilation"):
        a = getattr(x, field)
        verify(a.shape == (n, 48) and a.dtype == np.bool_, f"probe branch layout {field}")
    np.testing.assert_array_equal(x.flags[:, 1], x.supply.sum(axis=1))
    verify(
        np.isfinite(x.features).all() and np.isfinite(x.first).all() and np.isfinite(x.min_abs_logit), "probe values"
    )


def numerical_comparison(candidate, reference):
    """Entrywise physical response errors, using the existing FD error scales."""
    a, b = np.asarray(candidate, dtype=np.float64), np.asarray(reference, dtype=np.float64)
    verify(a.shape == b.shape and np.isfinite(a).all() and np.isfinite(b).all(), "response matrix shape or values")
    delta = a - b
    norm = np.maximum(np.abs(a), np.abs(b))
    scaled = abs(delta) / (1e-6 + 1e-4 * norm)
    relative = np.divide(delta, b, out=np.zeros_like(delta), where=b != 0)
    relative_object = relative.astype(object)
    relative_object[b == 0] = None
    return dict(
        candidate=a.tolist(),
        physical=b.tolist(),
        delta=delta.tolist(),
        relative_delta=relative_object.tolist(),
        scaled_error=scaled.tolist(),
        sign_equal=(np.sign(a) == np.sign(b)).tolist(),
        sign_disagreements=int((np.sign(a) != np.sign(b)).sum()),
        entries_above_gate=int((scaled > 1).sum()),
        max_absolute=float(abs(delta).max()),
        max_scaled=float(scaled.max()),
        relative_l2=float(np.linalg.norm(delta) / np.linalg.norm(b)) if np.linalg.norm(b) else None,
    )


def fidelity(record, reference):
    """Compare actual parameter responses independently of AD consistency."""
    verify(record["steps"] == reference["steps"], "FD step mismatch")
    out = dict(
        jacobian=numerical_comparison(record["jacobian"], reference["jacobian"]),
        gradient=numerical_comparison(record["grad"], reference["grad"]),
        baseline=numerical_comparison(record["value"], reference["value"]),
        fd=[
            dict(step=h, **numerical_comparison(a, b))
            for h, a, b in zip(record["steps"], record["fd"], reference["fd"], strict=True)
        ],
        vcmax=[],
    )
    base, ref_base = record["response"][1], reference["response"][1]
    for r, s in zip(record["response"], reference["response"], strict=True):
        verify(r["vcmax_scale"] == s["vcmax_scale"], "VCMAX response scale")
        delta, ref_delta = (
            np.asarray(r["features"]) - base["features"],
            np.asarray(s["features"]) - ref_base["features"],
        )
        keys = ("GPP", "NPP", "resp_maint", "resp_growth")
        p = [r["prefix_flux_sums"][k] for k in keys]
        b = [s["prefix_flux_sums"][k] for k in keys]
        p0 = [base["prefix_flux_sums"][k] for k in keys]
        b0 = [ref_base["prefix_flux_sums"][k] for k in keys]
        out["vcmax"].append(
            dict(
                scale=r["vcmax_scale"],
                features=numerical_comparison(r["features"], s["features"]),
                feature_response=numerical_comparison(delta, ref_delta),
                prefix_flux=numerical_comparison(p, b),
                prefix_response=numerical_comparison(np.asarray(p) - p0, np.asarray(b) - b0),
                prefix_zeros=dict(
                    candidate=r["prefix_zeros"],
                    physical=s["prefix_zeros"],
                    candidate_change=r["prefix_zeros"] - base["prefix_zeros"],
                    physical_change=s["prefix_zeros"] - ref_base["prefix_zeros"],
                ),
                branch_events=dict(candidate=r["events"], physical=s["events"]),
            )
        )
    out["fd_branch_events"] = []
    for a, b in zip(record["branch_changes"], reference["branch_changes"], strict=True):
        verify(a["h"] == b["h"] and a["axis"] == b["axis"], "FD branch metadata")
        out["fd_branch_events"].append(dict(h=a["h"], axis=a["axis"], candidate=a["events"], physical=b["events"]))
    return out


def physical_receipt(path, origin, params, record):
    r = read_json(path)
    verify(r["origin"] == origin and r["origin"]["mode"] == "control", "physical reference origin")
    verify(
        r["physics"] == record["physics"] and r["runtime"]["source_sha256"] == record["runtime"]["source_sha256"],
        "physical reference package",
    )
    verify(r["source"] == scripts(package.SOURCES + ("compact_run",)), "physical reference model code")
    verify(r["script"] == scripts(("compact_sensitivity",)), "physical reference sensitivity code")
    verify(
        r["days"] == record["days"] == DAYS and r["prefix_days"] == PREFIX and r["steps"] == record["steps"],
        "physical reference dates and steps",
    )
    verify(tuple(r["parameter_axes"]) == PARAMS and tuple(r["scores"]) == SCORES, "physical reference axes")
    np.testing.assert_array_equal(r["physical_values"], params)
    np.testing.assert_array_equal(r["projection"], SCALE)
    verify(
        np.asarray(r["jacobian"]).shape == (4, 6) and np.asarray(r["fd"]).shape == (len(record["steps"]), 4, 6),
        "physical reference derivative layout",
    )
    verify([a["vcmax_scale"] for a in r["response"]] == list(VCMAX), "physical response scale layout")
    expected = physical.assess(np.asarray(r["jacobian"]), np.asarray(r["grad"]), np.asarray(r["fd"]))
    verify(expected == r["comparison"], "physical reference assessment")
    return r


def peak(proc):
    value = proc.memory_info().peak_wset / 2**20
    verify(value < LIMIT_MIB, f"memory ceiling {value:.1f} MiB")
    return value


class Bench:
    def __init__(self, record, proc, output, repeats):
        self.record, self.proc, self.output, self.repeats = record, proc, output, repeats

    def persist(self):
        self.record["peak_mib"] = peak(self.proc)
        write(self.output / "run.json", self.record)

    def build(self, name, fn, *example):
        import jax

        exe, timing = compile_checked(fn, *example)
        self.record["builds"][name] = timing
        self.record["samples"][name] = []
        self.persist()
        print("built", name, timing, flush=True)

        def call(*values, label=None):
            result = None
            local = []
            for _ in range(self.repeats):
                out, sample = execute(exe, *values)
                result_now = jax.device_get(out)
                if result is None:
                    result = result_now
                else:
                    jax.tree.map(np.testing.assert_array_equal, result, result_now)
                local.append(sample)
            self.record["samples"][name].append(dict(arm=label, timing=local))
            self.persist()
            return result

        return call


def run(args):
    import os

    t, c = perf_counter(), process_time()
    proc, ident = runtime(args)
    import jax

    from .daily_fit import load_fit

    verify(args.repeats >= 3, "minimum 3 timing repetitions")
    verify(args.steps == list(STEPS), "match archived physical FD steps")
    record = dict(
        **identity(args),
        runtime=ident,
        source=scripts(
            package.SOURCES
            + (
                "compact_run",
                "compact_sensitivity",
                "daily_boundary",
                "daily_fit",
                "daily_labels",
                "daily_reduced",
                "daily_canopy",
                "daily_sensitivity",
            )
        ),
        builds={},
        samples={},
        mode="daily_reduced",
        parameter_axes=PARAMS,
        scores=SCORES,
        projection=SCALE.tolist(),
        days=DAYS,
        prefix_days=PREFIX,
        steps=args.steps,
        repeats=args.repeats,
        environment={
            k: os.getenv(k)
            for k in (
                "OPENBLAS_NUM_THREADS",
                "OMP_NUM_THREADS",
                "MKL_NUM_THREADS",
                "PJRT_NPROC",
                "JAX_ENABLE_X64",
                "JAX_PLATFORMS",
            )
        },
    )
    (site, column, params, days, _, _), origin, _ = package.load(args.case, ident, record["physics"], learned=False)
    fit = read_json(args.fit / "run.json")
    verify(
        fit["physics"] == record["physics"] and fit["runtime"]["source_sha256"] == ident["source_sha256"],
        "daily training physical package",
    )
    verify(fit["source"] == scripts(("daily_fit", "daily_boundary", "daily_labels")), "daily training sources")
    entries = [s for s in fit["inputs"] if s["site"] == origin["bundle"]["site_code"]]
    verify(len(entries) <= 1 and all(s["case"] == origin["case"] for s in entries), "training site identity")
    p, norm, receipt = load_fit(args.fit, args.checkpoint)
    verify(receipt["report"] == file_sha(args.fit / "run.json"), "fit record SHA")
    part = interval(days, int(column.clock), 0, DAYS)
    q = np.ones(4, dtype=np.float64)
    record.update(
        origin=origin,
        fit=receipt,
        within_training_site=bool(entries),
        training_days=fit["days"],
        physical_values=params.tolist(),
        load_cpu_s=process_time() - c,
        load_wall_s=perf_counter() - t,
    )
    ref = physical_receipt(args.physical, origin, params, record)
    record.update(physical_receipt=file_sha(args.physical), physical_comparison=ref["comparison"])
    args.output.mkdir(parents=True, exist_ok=False)
    bench = Bench(record, proc, args.output, args.repeats)
    bench.persist()

    # Weather and initialization cache depend only on fixed weights/initial column, never q.
    prepare_args = jax.block_until_ready(jax.device_put((p, norm, column, part)))
    build_cache = bench.build("weather_cache", prepare, *prepare_args)
    initial, encoded = build_cache(*prepare_args, label="prepare")
    values = jax.block_until_ready(jax.device_put((site, initial, params, encoded, p, norm)))
    public_values = jax.block_until_ready(jax.device_put((site, column, params, part, p, norm)))
    q = jax.device_put(q)
    run_public = bench.build("public_forward", public, q, *public_values)
    all_in = run_public(q, *public_values, label="base")
    run_cached = bench.build("cached_forward", cached, q, *values)
    cached_out = run_cached(q, *values, label="base")
    record["public_alignment"] = compare_arrays(cached_out, all_in)
    final, daily = cached_out
    np.testing.assert_array_equal(daily.clock, part.end_clock)
    verify(int(final.clock) == int(daily.clock[-1]) and daily.carbon.valid.all(), "valid complete forward")
    record["base_daily"] = package.save_npz(args.output / "base_daily.npz", package.flatten(daily))
    record["base_final"] = package.save_npz(args.output / "base_final.npz", package.flatten(dict(state=final)))
    bench.persist()

    forward_jacobian = bench.build("forward_jacobian", jacobian, q, *values)
    (loss, jvalues), (jloss, jvp) = forward_jacobian(q, *values, label="base")
    verify(np.isfinite(jvp).all(), "nonfinite JVP")
    np.testing.assert_allclose(jvp @ SCALE, jloss, rtol=1e-10, atol=1e-10)
    record.update(jacobian=jvp.tolist(), value=jvalues.tolist(), scalar=float(loss), dot=jloss.tolist())
    bench.persist()

    def remat(z, *v):
        return projection(z, *v, remat=True)

    reverse = bench.build("reverse", jax.value_and_grad(remat, has_aux=True), q, *values)
    (rloss, rvalues), grad = reverse(q, *values, label="base")
    np.testing.assert_allclose(rloss, loss, rtol=1e-10, atol=1e-9)
    np.testing.assert_allclose(rvalues, jvalues, rtol=1e-10, atol=1e-9)
    record["grad"] = grad.tolist()
    bench.persist()
    predict = bench.build("diagnostic_forward", probe, q, *values)
    raw = {}

    def call(mult, label):
        result = predict(mult, *values, label=label)
        validate_probe(result)
        raw[label] = result
        return result

    base = call(q, "base")
    np.testing.assert_allclose(base.features, jvalues, rtol=1e-10, atol=1e-9)
    response = []
    for scale in VCMAX:
        x = base if scale == 1.0 else call(q * np.array([scale, 1.0, 1.0, 1.0]), f"vcmax_{scale}")
        response.append(
            dict(
                vcmax_scale=scale,
                features=x.features.tolist(),
                events=branch_events(base, x),
                prefix_flux_sums={OBS[k]: float(x.first[k]) for k in (0, 1, 4, 5)},
                prefix_zeros=int(x.prefix_zeros),
                min_abs_supply_logit=float(x.min_abs_logit),
            )
        )
    record["response"] = response
    bench.persist()

    differences, events = [], []
    for h in args.steps:
        matrix = []
        for axis, v in zip(PARAMS, np.eye(4), strict=True):
            pair = [call(q + sign * h * v, f"{axis}_{h}_{sign}") for sign in (-1, 1)]
            matrix.append((pair[1].features - pair[0].features) / (2 * h))
            events.append(dict(h=h, axis=axis, events=[branch_events(base, x) for x in pair]))
        differences.append(matrix)
    fd = np.asarray(differences)
    record.update(
        fd=fd.tolist(),
        branch_changes=events,
        comparison=physical.assess(jvp, grad, fd),
        base_gate=dict(
            min_abs_logit=float(base.min_abs_logit),
            zero_gpp=int(base.flags[:, 0].sum()),
            supplied_half_hours=int(base.supply.sum()),
            roots_are_auxiliary_softmax=True,
        ),
    )
    record["fidelity"] = fidelity(record, ref)
    arrays = {}
    for key, x in raw.items():
        for field in ("flags", "emitted_gate", "supply", "assimilation"):
            arrays[key + "." + field] = getattr(x, field)
    record["branch_archive"] = package.save_npz(args.output / "branches.npz", arrays)
    record.update(cpu_s=process_time() - c, wall_s=perf_counter() - t, complete=True)
    bench.persist()
    print(record["comparison"], record["peak_mib"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "cache", "case", "fit", "physical", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--checkpoint", type=int)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--steps", nargs="+", type=float, default=list(STEPS))
    parser.add_argument("--cpu", type=int, default=14)
    run(parser.parse_args())
