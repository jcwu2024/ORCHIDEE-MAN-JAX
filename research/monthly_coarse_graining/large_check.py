"""D3. Directional AD and full-horizon Adam checks for the actual two losses."""

from time import perf_counter, process_time

import numpy as np
import psutil

from . import bridge_origin_check, checked_fit, compact_run, shared_fit
from . import teacher50_store as store
from .delivery_capture import verify

RATE = bridge_origin_check.RATE


def objective(kind):
    from . import large_loss

    verify(kind in RATE, "training mode")
    return checked_fit.preserve_checks(large_loss.conditional if kind == "conditional" else large_loss.objective)


def prefix(example, years):
    import jax

    n = years * 365
    verify(0 < n <= len(example.obs) and int(example.case.days.end_clock[n - 1]) == n * 48, "prefix boundary")

    def sliced(x):
        return x[:n]

    case = example.case._replace(days=jax.tree.map(sliced, example.case.days))
    rest = [jax.tree.map(sliced, x) for x in example.sample[1:]]
    sample = type(example.sample)(example.sample.initial, *rest)
    return example._replace(case=case, sample=sample, obs=sliced(example.obs))


def compare(p, norm, batch, kind, *, capture=None):
    """Reverse/forward identity on the real loss. Also retain the finite-step scale sweep."""
    import jax

    fn = objective(kind)
    values = jax.device_put((p, norm, *batch))
    rev, build = compact_run.compile_checked(jax.value_and_grad(fn, has_aux=True), *values)
    ((loss, (parts, stats)), grad), timing = compact_run.execute(rev, *values)
    verify(all(np.isfinite(x).all() for x in jax.tree.leaves((loss, parts, stats, grad))), "nonfinite gradient")
    init, step = shared_fit.optimizer(RATE[kind])
    new, moments, gn, dn = jax.block_until_ready(step(p, init(p), grad))
    verify(
        float(gn) > 0 and float(dn) > 0 and all(np.isfinite(x).all() for x in jax.tree.leaves((new, moments, gn, dn))),
        "update",
    )
    if capture is not None:
        capture(grad, float(loss), float(gn), build, timing)
    direction = jax.tree.map(lambda v: v / gn, grad)

    def tangent(weights, vector, *rest):
        return jax.jvp(lambda q: fn(q, *rest)[0], (weights,), (vector,))

    args = (values[0], direction, *values[1:])
    fwd, fbuild = compact_run.compile_checked(tangent, *args)
    (val, jvp), ftiming = compact_run.execute(fwd, *args)
    np.testing.assert_allclose(val, loss, rtol=1e-9, atol=1e-10)
    np.testing.assert_allclose(jvp, gn, rtol=1e-7, atol=1e-9)
    fd = []
    for h in (1e-4, 1e-6, 1e-8):
        losses = []
        for sign in (1, -1):
            moved = jax.tree.map(lambda a, d: a + sign * h * d, p, direction)
            (result, _), _time = compact_run.execute(rev, moved, *values[1:])
            losses.append(float(result[0]))
        approx = (losses[0] - losses[1]) / (2 * h)
        fd.append(dict(h=h, slope=approx, relative_error=abs(approx - float(gn)) / float(gn)))
    return dict(
        loss=float(loss),
        stats=stats.tolist(),
        parts=parts.tolist(),
        grad_norm=float(gn),
        update_norm=float(dn),
        jvp=float(jvp),
        fd=fd,
        reverse_build=build,
        reverse=timing,
        forward_build=fbuild,
        forward=ftiming,
    )


def train_probe(p, norm, batch, kind, record, *, steps=4):
    """One trajectory per full gradient, no hand-forward of weights to the next experiment."""
    import jax

    verify(steps >= 2, "include a hot run")
    fn = objective(kind)
    init, update = shared_fit.optimizer(RATE[kind])
    moments = init(p)
    args, record["put"] = compact_run.measured(lambda: jax.block_until_ready(jax.device_put((norm, *batch))))
    exe, record["build"] = compact_run.compile_checked(jax.value_and_grad(fn, has_aux=True), p, *args)
    proc = psutil.Process()
    available = psutil.virtual_memory().available
    record.update(rate=RATE[kind], available_bytes=available, history=[])
    print(kind, "compiled", record["build"], "available", available, flush=True)
    if record["build"]["temp_bytes"] + 5 * 2**30 > available:
        raise MemoryError("insufficient available memory after lowering")
    for i in range(steps):
        start = perf_counter(), process_time()
        ((loss, (parts, summary)), g), time = compact_run.execute(exe, p, *args)
        p, moments, gn, dn = jax.block_until_ready(update(p, moments, g))
        verify(
            len(parts) == (10 if kind == "conditional" else 15)
            and all(np.isfinite(x).all() for x in jax.tree.leaves((loss, parts, summary, gn, dn, p, moments)))
            and float(gn) > 0
            and float(dn) > 0,
            "invalid training step",
        )
        r = dict(
            step=i + 1,
            loss=float(loss),
            terms=parts.tolist(),
            stats=summary.tolist(),
            grad_norm=float(gn),
            update_norm=float(dn),
            loss_grad=time,
            peak_mib=proc.memory_info().peak_wset / 2**20,
            **store.elapsed(start),
        )
        record["history"].append(r)
        print(kind, i + 1, r["loss"], r["grad_norm"], r["wall_s"], r["peak_mib"], flush=True)
        del g
    for k in ("wall_s", "cpu_s"):
        record["median_" + k] = float(np.median([r[k] for r in record["history"][1:]]))
