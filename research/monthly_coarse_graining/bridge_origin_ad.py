"""Post-fit D1 timing and local derivative check for four parameters at 021.

All weights are frozen. Only the scale of the reported observation projection
uses physical reference values. It is separate from the 1985-cutoff training.
"""

import argparse
import traceback
from pathlib import Path
from time import perf_counter, process_time

import numpy as np

from . import bridge_origin_eval as ev
from . import bridge_runtime_core as core
from . import compact_package as pkg
from . import compact_run, daily_inverse, shared_gradient
from .checked_fit import preserve_checks
from .delivery_capture import sha, verify
from .fit_horizon import write
from .fit_water import identity, scripts
from .memory_inputs import runtime

SOURCES = (*ev.SOURCES, "bridge_runtime_core", "daily_inverse", "shared_gradient", "bridge_origin_ad")
GROUP = "cold"
SITE = ev.data.SITES[0]
N = 50 * 26


def projection(physical):
    z = core.observation(physical)
    verify(z.shape == (N,), "fifty complete years")
    sig = daily_inverse.normalize(z)
    verify(np.isfinite(sig).all() and np.all(sig > 0), "positive fixed scales")
    return sig, np.linspace(0.5, 1.5, N) / (N * sig)


def operators():
    import jax
    import jax.numpy as jnp

    def output(q, case, p, norm):
        _, d = ev.forward(q, case, p, norm, remat=True)
        return daily_inverse.observe(d.obs)

    checked = preserve_checks(output)

    def tangent(q, direction, *args):
        return jax.jvp(lambda a: checked(a, *args), (q,), (direction,))

    def reverse(q, c, *args):
        return jax.value_and_grad(lambda a: jnp.vdot(c, checked(a, *args)))(q)

    return tangent, reverse


def align(jac, c, g):
    verify(jac.shape == (N, 4) and c.shape == (N,) and g.shape == (4,), "adjoint shape")
    direct = c @ jac
    verify(np.isfinite(direct).all() and np.isfinite(g).all(), "nonfinite parameter sensitivity")
    err = abs(direct - g)
    bound = 1e-8 * (1 + np.maximum(abs(direct), abs(g)))
    return dict(
        forward=direct.tolist(),
        reverse=g.tolist(),
        error=err.tolist(),
        limit=bound.tolist(),
        passed=bool((err <= bound).all()),
    )


def switches(reference, fields):
    def diff(x, y):
        mask = x != y
        return dict(days=int(mask.sum()), first_day=int(np.argmax(mask) + 1) if mask.any() else None)

    return dict(
        zero=diff(reference["obs"][:, 0] == 0, fields["obs"][:, 0] == 0),
        **{k: diff(reference[k], fields[k]) for k in ("active", "supplied")},
    )


def timing(samples):
    hot = [r["wall_s"] for r in samples[1:]]
    return dict(calls=samples, median_s=float(np.median(hot)), min_s=min(hot), max_s=max(hot))


def measure(args, r, ident):
    import jax

    model, digest = ev.sealed(args.evaluation, GROUP)
    p, norm, stamp = ev.fit.weights(args.fit, GROUP)
    verify(model["model"] == stamp and model["runtime"] == ident, "forecast instance")
    label = ev.name(SITE, "strict", GROUP, 50, "base")
    attempt = model["attempts"][label]
    r.update(fit=stamp, forecast=digest, attempt=label)
    if attempt["status"] != "ok":
        r.update(status="strict_unavailable", error=attempt["error"])
        return
    base = pkg.read_npz(args.evaluation / (label + ".npz"), attempt["daily"])
    end = pkg.read_npz(args.evaluation / (label + "-end.npz"), attempt["final"])
    z = core.observation(base["obs"])
    sig, c = projection(ev.reference(args.root, SITE, GROUP)["obs"])
    case, proof = ev.data.weather(args.root, ident, SITE, GROUP)
    r.update(inputs=proof, params=case.params.tolist(), axes=list(compact_run.PARAMS), builds={})
    arrays = dict(sigma=sig, projection=c, baseline=z)
    q, *args0 = jax.block_until_ready(jax.device_put((np.ones(4), case, p, norm)))
    builds = r["builds"]
    forward, builds["forward"] = compact_run.compile_checked(ev.forward, q, *args0)
    samples = []
    for _ in range(4):
        (final, daily), call = compact_run.execute(forward, q, *args0)
        call.update(
            daily=ev.t.compare(pkg.flatten(daily), base), final=ev.t.compare(pkg.flatten(dict(state=final)), end)
        )
        samples.append(call)
    r["forward"] = timing(samples)
    print("forward", r["forward"]["median_s"], flush=True)
    tangent, reverse = operators()
    params = jax.device_put((q, c, *args0))
    adj, builds["vjp"] = compact_run.compile_checked(reverse, *params)
    samples = []
    for i in range(4):
        (value, g), call = compact_run.execute(adj, *params)
        np.testing.assert_allclose(value, c @ z, rtol=0, atol=1e-8)
        if i:
            np.testing.assert_array_equal(g, arrays["gradient"])
        arrays["gradient"] = np.asarray(g)
        samples.append(call)
        print("value_and_grad", i, call["wall_s"], float(value), np.asarray(g), flush=True)
    r.update(vjp=timing(samples), value=float(value))
    del adj
    directions = jax.device_put(np.eye(4))
    direct, builds["jvp"] = compact_run.compile_checked(tangent, q, directions[0], *args0)
    jac = np.empty((N, 4))
    r["jvp"] = []
    for i, v in enumerate(directions):
        (actual, derivative), call = compact_run.execute(direct, q, v, *args0)
        np.testing.assert_allclose(actual, z, rtol=0, atol=1e-8)
        jac[:, i] = derivative
        r["jvp"].append(call)
    arrays["jacobian"] = jac
    r["duality"] = align(jac, c, arrays["gradient"])
    r.update(status="ok" if r["duality"]["passed"] else "duality_failed", deltas=[])
    write(args.output / "progress.json", r)
    finite = np.full((len(core.STEPS), N, 4), np.nan)
    for i, step in enumerate(core.STEPS):
        for j in range(4):
            pair = {}
            for sign in (-1, 1):
                move = np.ones(4)
                move[j] += sign * step
                moved = jax.device_put(move)
                (error, result), call = compact_run.measured(lambda: jax.block_until_ready(forward(moved, *args0)))
                row = dict(axis=j, step=step, sign=sign, **call)
                if error.get() is not None:
                    row.update(status="failed", error=error.get())
                else:
                    fields = pkg.flatten(result[1])
                    np.testing.assert_array_equal(fields["clock"], base["clock"])
                    row.update(status="ok", events=switches(base, fields))
                    pair[sign] = core.observation(fields["obs"])
                    arrays[f"step{i}_axis{j}_sign{sign}"] = pair[sign]
                r["deltas"].append(row)
            if len(pair) == 2:
                finite[i, :, j] = (pair[1] - pair[-1]) / (2 * step)
    r["fd"] = shared_gradient.fd_agreement(jac, finite, sig)
    r["step_sizes"] = list(core.STEPS)
    r["relative_l2"] = [
        [
            float(np.linalg.norm((f[:, j] - jac[:, j]) / sig) / max(np.linalg.norm(jac[:, j] / sig), 1e-15))
            if np.isfinite(f[:, j]).all()
            else None
            for j in range(4)
        ]
        for f in finite
    ]
    r["arrays"] = pkg.save_npz(args.output / "sensitivity.npz", arrays)
    for k, v in pkg.read_npz(args.output / "sensitivity.npz", r["arrays"]).items():
        np.testing.assert_array_equal(v, arrays[k])
    print(r["duality"], r["relative_l2"], flush=True)


def run(args):
    start, cpu = perf_counter(), process_time()
    args.output.mkdir(parents=True, exist_ok=False)
    r = dict(site=SITE, group=GROUP, protocol=ev.t.PROTOCOL, source=scripts(SOURCES))
    try:
        proc, ident = runtime(args)
        r.update(identity(args), runtime=ident)
        verify(r["physics"] == ev.t.native.PHYSICS, "physical source")
        measure(args, r, ident)
        verify(r["source"] == scripts(SOURCES), "adjoint source changed")
        r.update(
            peak_mib=proc.memory_info().peak_wset / 2**20, wall_s=perf_counter() - start, cpu_s=process_time() - cpu
        )
        write(args.output / "run.json", r)
        write(args.output / "complete.json", dict(report=sha((args.output / "run.json").read_bytes())))
    except Exception:
        r.update(error=traceback.format_exc(), wall_s=perf_counter() - start, cpu_s=process_time() - cpu)
        write(args.output / "failure.json", r)
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "cache", "output", "evaluation", "fit"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--cpu", type=int, required=True)
    run(parser.parse_args())
