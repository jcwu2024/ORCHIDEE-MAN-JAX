"""Native signed daily recurrence, observed-branch probes and multiplier derivatives."""

from functools import partial
from types import SimpleNamespace

import numpy as np

from . import compact_package, daily_inverse, daily_run, forecast_inputs, shared_gradient
from .compact_run import PARAMS, interval
from .delivery_capture import verify

MASKS = ("emitted", "supply", "assimilation", "roots", "allocation", "zero")
REPEATS = 3
SOURCES = tuple(dict.fromkeys(forecast_inputs.SOURCES + shared_gradient.SOURCES + ("forecast_probe",)))


def functions(family):
    """Plug the unchanged encoders and signed scans into the historical gradient harness."""
    from . import architecture_model, rooted_model, signed_rooted

    verify(family in forecast_inputs.FAMILIES, "unregistered network")
    if family in ("m48", "m96"):
        encode, scan = rooted_model.encode, signed_rooted.scan
    else:
        encode = partial(architecture_model.encode, variant=family)
        scan = partial(architecture_model.scan, variant=family, signed=True)
    module = SimpleNamespace(begin=rooted_model.begin, encode=encode, scan=scan)
    return shared_gradient.model_functions(SimpleNamespace(module=lambda: module))


def measure(cache, record, key, fn, *args):
    exe, build = cache.build(key, fn, *args)
    _, warm = cache.call(exe, *args)
    timings = []
    for _ in range(REPEATS):
        result, timing = cache.call(exe, *args)
        timings.append(timing)
    record["builds"][key] = build
    record["timings"][key] = dict(warm=warm, measurements=timings)
    return result


def baseline(cache, fns, p, norm, case, archive):
    import jax

    prepare, forward = fns[:2]
    record = dict(builds={}, timings={})
    days = interval(case.days, int(case.state.clock), 0, shared_gradient.DAYS)
    weather = jax.block_until_ready(jax.device_put((p, norm, case.state, days)))
    initial, encoded = measure(cache, record, "weather", prepare, *weather)
    values = jax.block_until_ready(jax.device_put((case.site, initial, case.params, encoded, p, norm)))
    end, daily = measure(cache, record, "forward", forward, np.ones(4), *values)
    fields = compact_package.flatten(daily)
    verify(np.all(fields["carbon.live_carbon"] >= 0), "negative live stock")
    record.update(
        audit=daily_run.audit(fields, initial, end), alignment=shared_gradient.compare_forward(fields, archive)
    )
    return record, values, fields


def masks(prefix, probe):
    return {prefix + "." + k: np.packbits(np.asarray(getattr(probe, k)), axis=None) for k in MASKS}


def central(observations, step):
    verify(len(observations) == 2 and step in shared_gradient.STEPS, "unregistered difference")
    if any(a is None for a in observations):
        return np.full(78, np.nan)
    return (observations[1] - observations[0]) / (2 * step)


def finite_differences(cache, record, probe, values, fields, obs):
    from jax.experimental.checkify import JaxRuntimeError

    q = np.ones(4)
    exe, record["builds"]["probe"] = cache.build("probe", probe, q, *values)
    ref, record["probe_time"] = cache.call(exe, q, *values)
    np.testing.assert_array_equal(np.asarray(ref.supply).sum(axis=1), fields["supplied"])
    np.testing.assert_allclose(ref.values, obs, rtol=1e-10, atol=1e-9)
    shapes = {k: list(np.shape(getattr(ref, k))) for k in MASKS}
    arrays = masks("base", ref)
    trials, changes, failures = [], [], []
    for step in shared_gradient.STEPS:
        columns = []
        for axis, name in enumerate(PARAMS):
            endpoints = []
            for sign in (-1, 1):
                row = dict(step=step, axis=name, sign=sign)
                try:
                    changed, timing = cache.call(exe, q + sign * step * np.eye(4)[axis], *values)
                    snapshot = np.asarray(changed.values)
                    if not np.isfinite(snapshot).all():
                        raise FloatingPointError("nonfinite observations")
                except (JaxRuntimeError, FloatingPointError) as exc:
                    cache.check_memory()
                    endpoints.append(None)
                    failures.append(dict(**row, reason=f"{type(exc).__name__}: {exc}"))
                    continue
                prefix = f"{step}.{axis}.{sign}"
                arrays[prefix + ".observations"] = snapshot
                arrays.update(masks(prefix, changed))
                endpoints.append(snapshot)
                changes.append(dict(**row, timing=timing, events=shared_gradient.events(ref, changed)))
            columns.append(central(endpoints, step))
        trials.append(np.stack(columns, axis=1))
    record.update(
        mask_shapes=shapes, baseline_min_abs_logit=float(ref.min_logit), branch_changes=changes, fd_failures=failures
    )
    return np.asarray(trials), arrays


def derivatives(cache, fns, values, fields, record, physical, folder):
    """The only target dependence is the projection used to test the transpose identity."""
    q = np.ones(4)
    sigma = daily_inverse.normalize(daily_inverse.observe(physical[: shared_gradient.DAYS]))
    weights = np.linspace(0.5, 1.5, 78) / (78 * sigma)
    matrix, reverse, probe = fns[2:]
    obs, jac = measure(cache, record, "jvp", matrix, q, *values)
    obs, jac = np.asarray(obs), np.asarray(jac)
    np.testing.assert_allclose(obs, daily_inverse.observe(fields["obs"]), rtol=1e-10, atol=1e-9)
    verify(jac.shape == (78, 4) and np.isfinite(jac).all(), "invalid forward derivative")
    scalar, grad = measure(cache, record, "vjp", reverse, q, weights, *values)
    np.testing.assert_allclose(scalar, np.dot(weights, obs), rtol=1e-10, atol=1e-9)
    grad = np.asarray(grad)
    verify(grad.shape == (4,) and np.isfinite(grad).all(), "invalid reverse derivative")
    fd, arrays = finite_differences(cache, record, probe, values, fields, obs)
    check = shared_gradient.agreement(jac, grad, fd, sigma, weights)
    folder.mkdir(parents=True, exist_ok=False)
    arrays.update(jacobian=jac, observations=obs, gradient=grad, sigma=sigma, weights=weights)
    record.update(
        agreement=check,
        daily=compact_package.save_npz(folder / "daily.npz", fields),
        arrays=compact_package.save_npz(folder / "derivatives.npz", arrays),
    )
    return jac


def restored_probe(arrays, shapes, name):
    branches = {}
    for k in MASKS:
        data = arrays[name + "." + k]
        n = int(np.prod(shapes[k]))
        verify(data.dtype == np.uint8 and data.shape == ((n + 7) // 8,), "packed branch length")
        branches[k] = np.unpackbits(data, count=n).reshape(shapes[k]).astype(bool)
    return SimpleNamespace(**branches)


def readback(folder, record):
    """Reconstruct every observed event and finite difference from the saved perturbations."""
    arrays = compact_package.read_npz(folder / "derivatives.npz", record["arrays"])
    fields = compact_package.read_npz(folder / "daily.npz", record["daily"])
    np.testing.assert_allclose(arrays["observations"], daily_inverse.observe(fields["obs"]), rtol=1e-10, atol=1e-9)
    shapes = record["mask_shapes"]
    ref = restored_probe(arrays, shapes, "base")
    changes = {(x["step"], x["axis"], x["sign"]): x for x in record["branch_changes"]}
    missing = {(x["step"], x["axis"], x["sign"]) for x in record["fd_failures"]}
    verify(
        not changes.keys() & missing
        and len(changes) + len(missing) == 24
        and len(record["branch_changes"]) + len(record["fd_failures"]) == 24,
        "incomplete finite-difference records",
    )
    fd = []
    for step in shared_gradient.STEPS:
        columns = []
        for axis, name in enumerate(PARAMS):
            values = []
            for sign in (-1, 1):
                key = step, name, sign
                prefix = f"{step}.{axis}.{sign}"
                if key in missing:
                    verify(prefix + ".observations" not in arrays, "failed direction retained as successful")
                    values.append(None)
                else:
                    other = restored_probe(arrays, shapes, prefix)
                    verify(shared_gradient.events(ref, other) == changes[key]["events"], "changed branch events")
                    values.append(arrays[prefix + ".observations"])
            columns.append(central(values, step))
        fd.append(np.stack(columns, axis=1))
    jac, grad, sigma, weights = (arrays[k] for k in ("jacobian", "gradient", "sigma", "weights"))
    np.testing.assert_array_equal(weights, np.linspace(0.5, 1.5, 78) / (78 * sigma))
    verify(
        shared_gradient.agreement(jac, grad, np.asarray(fd), sigma, weights) == record["agreement"],
        "derivative diagnostics changed",
    )
    return fields, jac, sigma
