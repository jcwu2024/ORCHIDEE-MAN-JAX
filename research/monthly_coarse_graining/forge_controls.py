"""D10 real-station controls. No fit or selection, no observations from development or test."""

from functools import partial
from time import perf_counter, process_time

import numpy as np

from . import forge_pool as spec
from . import forge_runtime as runtime
from . import teacher50_store as store
from .delivery_capture import verify
from .fit_horizon import write


def close(a, b):
    import jax

    verify(jax.tree.structure(a) == jax.tree.structure(b), "structure mismatch")
    peak = 0.0
    for x, y in zip(jax.tree.leaves(a), jax.tree.leaves(b), strict=True):
        x, y = np.asarray(x), np.asarray(y)
        verify(x.shape == y.shape and x.dtype == y.dtype and np.isfinite(x).all() and np.isfinite(y).all(), "shape")
        if x.dtype.kind in "biu":
            np.testing.assert_array_equal(x, y)
        else:
            peak = max(peak, float(np.max(np.abs(x - y), initial=0)))
    verify(peak <= 1e-8, f"max absolute difference {peak}")
    return peak


def call(fn, *args):
    import jax
    from jax.experimental import checkify

    err, v = jax.block_until_ready(jax.jit(checkify.checkify(fn))(*args))
    err.throw()
    return v


def reference(stage, x, p, norm):
    import jax
    from jax.experimental import checkify

    from . import forge_steps as steps
    from . import large_check, multisoil_net

    kind = "conditional" if stage == "P" else "joint"
    raw = multisoil_net.item(large_check.prefix(x, 1), kind)
    if stage == "P":
        sample, r0, reset, h, y, soil = raw
        seq = type(sample)(sample.initial, *jax.tree.map(lambda v: v[:73], sample[1:]))
        raw = (seq, r0, reset, h, y[:73], soil)
    ref, refgrad = call(jax.value_and_grad(large_check.objective(kind), has_aux=True), p, norm, *raw)
    fn = steps.segment(stage, stage == "J")
    inputs = steps.window([steps.item(x, stage)], stage, 0, spec.STAGES[stage][1], None)
    acc = jax.tree.map(np.zeros_like, p)
    loss, _, parts, stats, grad = steps.checked(fn(p, norm, inputs, acc))
    delta = close(ref, (loss[0], (parts[0], stats[0])))
    grad_delta = close(grad, refgrad)
    invalid = list(inputs)
    if stage == "P":
        invalid[2] = np.zeros_like(inputs[2])
    else:
        days = invalid[4]
        invalid[4] = days._replace(end_clock=days.end_clock + 48)
    try:
        steps.checked(fn(p, norm, tuple(invalid), acc))
    except checkify.JaxRuntimeError as e:
        reason = str(e)
    else:
        raise AssertionError("silent invalid primal")
    return dict(max_value=delta, max_gradient=grad_delta, rejected=reason)


def continuity(x, arm, norm):
    import jax
    import jax.numpy as jnp

    from . import forge_method as model
    from . import forge_steps as steps
    from . import large_loss, multisoil_net

    p = model.initialize(arm)
    if arm == "intraday":
        q, out = p["intraday"]
        p = dict(p, intraday=(q, out + 0.01 * jnp.eye(out.shape[0])))
    # Conditioned memory, roots and supply across both an intra-year and a Jan 1 boundary.
    example = steps.item(x, "P")

    def cond(start, length, state):
        args = steps.window([example], "P", start, length, state)
        v = call(model.conditional, p, norm, *jax.tree.map(lambda a: a[0], args))
        return jax.tree.map(lambda a: a[None], v[1][0])

    direct = cond(0, 438, None)
    history = None
    for start in range(0, 438, 73):
        history = cond(start, 73, history)
    cond_delta = close(direct, history)
    site, column, params, seed, days, _ = multisoil_net.item(x, "joint")
    before = jax.tree.map(lambda a: a[:365], days)
    after = jax.tree.map(lambda a: a[365:380], days)
    together = jax.tree.map(lambda a: a[:380], days)
    roll = partial(model.rollout, remat=False)
    first = partial(roll, cold=True)
    whole = call(first, p, norm, site, column, params, seed, together)
    state, head = call(first, p, norm, site, column, params, seed, before)
    end, tail = call(partial(roll, cold=False), p, norm, site, state, params, seed, after)
    joined = jax.tree.map(lambda a, b: np.concatenate((a, b)), head, tail)
    joint_delta = close(whole, (end, joined))
    result = dict(conditioned_state=cond_delta, joint_trajectory=joint_delta, clock=int(end.clock))
    if arm == "m96":
        control = call(partial(large_loss.unroll, remat=False), p, norm, site, column, params, seed, together)
        zero = call(first, model.initialize("intraday"), norm, site, column, params, seed, together)
        result.update(legacy=close(whole, control), zero_residual=close(whole, zero))
    return result


def run(a):
    start = perf_counter(), process_time()
    proc, device, data, info = runtime.start(a, "forge_controls")
    from . import forge_method as model
    from .training_timing import memory

    d = a.root / spec.OUT / "controls" / f"{a.attempt:02}"
    d.mkdir(parents=True)
    r = dict(runtime=info, parity={}, carry={})
    norm = spec.norm(data)
    for stage in ("P", "J"):
        s = spec.groups(stage)[1][0][0]
        x = spec.read(a.root, s, data)
        r["parity"][stage] = dict(site=s, **reference(stage, x, model.initialize("m96"), norm))
        print(stage, r["parity"][stage], flush=True)
        write(d / "progress.json", r)
    for arm in spec.ARMS:
        r["carry"][arm] = dict(site=s, **continuity(x, arm, norm))
        print(arm, r["carry"][arm], flush=True)
        write(d / "progress.json", r)
    runtime.finish(info)
    r.update(**store.elapsed(start), memory=memory(proc, device))
    print(store.seal(d, r))


if __name__ == "__main__":
    parser = runtime.parser(__doc__)
    parser.add_argument("--attempt", type=int, default=1)
    run(parser.parse_args())
