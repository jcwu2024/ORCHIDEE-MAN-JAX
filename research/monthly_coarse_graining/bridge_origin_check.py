"""Check actual cold/warm training derivatives and a discarded optimizer step."""

from functools import partial

import numpy as np

from . import bridge_origin_data as data
from . import checked_fit, compact_run, rooted_fit, shared_fit, training_probe
from .delivery_capture import verify

RATE = dict(conditional=0.002, joint=0.00025)


def objective(group, kind):
    from . import bridge_origin_loss as cold

    verify(group in data.START and kind in RATE, "training mode")
    if kind == "conditional":
        f = cold.conditional if group == "cold" else rooted_fit.conditional
    else:
        f = cold.objective if group == "cold" else partial(training_probe.objective, block=0)
    return checked_fit.preserve_checks(f)


def compare(p, norm, batch, group, kind):
    """Reverse/forward identity on the real loss. Also retain the finite-step scale sweep."""
    import jax

    fn = objective(group, kind)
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


def check(root, ident, group, p, norm):
    """Two complete years at 021, using the actual six-year training normalization."""
    site = data.SITES[0]
    raw, proof = data.weather(root, ident, site, group)
    case = raw._replace(days=data.t.prefix(raw.days, data.CLOCK[group], 2))
    row = data.manifest(root, group)[site]
    folder, digest, info = data.label_info(root, site, group, row)
    arm, params, sample, obs = next(data.examples(folder, info, group, case, proof))
    verify(arm == "base", "gradient sample")
    result = {}
    for kind in RATE:
        batch = data.item(case, params, sample, obs, kind)
        result[kind] = r = compare(p, norm, batch, group, kind)
        print(group, kind, r["loss"], r["grad_norm"], r["jvp"], r["fd"], flush=True)
    return dict(key=[site, arm], labels=digest, years=2, checks=result, retained_updates=0)
