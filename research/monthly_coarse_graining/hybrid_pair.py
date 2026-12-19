"""Compare complete physical and learned later-day windows on identical forcing and CPU.

The first day in each window is from that model's own independent trajectory.
The objective uses the same six synthetic observations in both arms. A
packet run keeps all restart fields. An observation run permits compiler
elimination of fields that do not affect these observations.
"""

import argparse
import gc
import os
from pathlib import Path
from time import perf_counter, process_time

from .delivery_capture import verify
from .fit_horizon import write
from .fit_water import identity, scripts
from .hybrid_check import align_endpoint, build, gap, labels, read_window
from .hybrid_window import LIVE
from .memory_inputs import runtime
from .paired_cost import paired


def protocol(meta):
    return {
        key: meta[key]
        for key in (
            "site",
            "year",
            "days",
            "clock",
            "checkpoint",
            "forcing_sha",
            "deck_sha256",
            "physics",
            "parameters",
            "arjv",
            "vcmax_scale",
            "scripts",
        )
    }


def tasks(predict, packet):
    """Differentiation has only the four scalar physical inputs as independent coordinates."""
    import jax
    import jax.numpy as jnp

    def forward(p, q, norm, data, target, scale):
        last, obs = predict(p, q, norm, data)
        value = 0.5 * jnp.mean(jnp.square((obs - target) / scale))
        return value, (last if packet else None, obs)

    def reverse(*args):
        (value, aux), gradient = jax.value_and_grad(forward, argnums=1, has_aux=True)(*args)
        return value, aux, gradient

    def tangent(p, q, norm, data, target, scale, direction):
        def estimate(coordinates):
            return forward(p, coordinates, norm, data, target, scale)

        value, derivative, aux = jax.jvp(estimate, (q,), (direction,), has_aux=True)
        return value, aux, derivative

    return forward, reverse, tangent


def verify_point(output, expected, final):
    import numpy as np

    from .retained_joint import state_comparison

    value, (last, obs) = output[:2]
    verify(np.isfinite(value), "loss")
    np.testing.assert_allclose(obs, expected, rtol=1e-10, atol=1e-7)
    gaps = dict(obs_max=float(np.max(abs(np.asarray(obs) - expected))))
    if last is not None:
        verify(int(last.tstep) == int(final.tstep), "local endpoint step")
        verify(
            int(last.source_clock_runtime.last_applied_istp) == int(final.source_clock_runtime.last_applied_istp),
            "source endpoint step",
        )
        gaps.update(state_comparison((last,), final))
    return gaps


def finite_check(fwd, base, grad):
    """Fixed steps, no optimum step selection. Keep small and sign-changing responses visible."""
    import numpy as np

    out = []
    for h in (1e-4, 1e-5):
        slopes = []
        for direction in np.eye(4):

            def shift(step):
                return float(fwd(base[0], base[1] + step * direction, *base[2:])[0])

            slopes.append((shift(h) - shift(-h)) / (2 * h))
        out.append(
            dict(
                h=h,
                fd=slopes,
                relative_vector_gap=gap(grad, np.asarray(slopes)),
                abs_gap=np.abs(grad - slopes).tolist(),
            )
        )
    return out


def prepare_arm(args, path, ident, report, *, active=False):
    import jax
    import numpy as np

    from jax_orchidee.driver import orchestration as d

    from .hybrid_block import OBSERVABLES, admit, evaluator

    meta, rows, cfg, context, first, final, p, norm, digest = read_window(path, ident)
    key = meta["name"]
    if active:
        verify(key == "control" and p is None, "active columns require a physical window")
        key = "active"
    verify(key not in report["arms"], "duplicate arm")
    verify(not report["arms"] or key != "control", "control must run first when paired")
    verify(meta["scripts"] == scripts(LIVE), "source does not match saved window")
    verify(protocol(meta) == report.setdefault("pair", protocol(meta)), "paired history, forcing and code")
    verify(meta["physics"] == report["physics"], "physical source")
    start = perf_counter()
    data, options = admit(cfg, context, first, meta["year"], meta["days"] - 1)
    clean, ledger = labels(args.source, meta, OBSERVABLES)
    # Force a nonzero residual in the control for an equally exercised gradient task.
    scale = np.array([1.0, 1.0, 10.0, 10.0, 1.0, 1.0])
    target = clean + 0.1 * scale
    verify(report.setdefault("label_ledger", ledger) == ledger, "matched targets")
    np.testing.assert_array_equal(report.setdefault("target", target.tolist()), target)
    report["fields"] = OBSERVABLES
    report["scale"] = scale.tolist()
    q = np.ones(4)
    base = jax.block_until_ready(jax.device_put((p, q, norm, data, target, scale)))
    ref = align_endpoint(data.state, d.fast_state_from_previous_packet(final))
    expected = np.array([[r[k] for k in OBSERVABLES] for r in rows[1:]])
    item = dict(
        window=digest,
        first=rows[0]["state_sha256"],
        last=rows[-1]["state_sha256"],
        input_s=perf_counter() - start,
        weights=meta.get("weights"),
        days=len(expected),
    )
    report["arms"][key] = item
    forward, reverse, tangent = tasks(evaluator(cfg, options, remat=args.remat), args.scope == "packet")
    fwd, item["build"] = build(forward, base)
    result = fwd(*base)
    item.update(match=verify_point(result, expected, ref), loss=float(result[0]), obs=result[1][1].tolist())
    expected_loss = 0.5 * np.mean(((expected - target) / scale) ** 2)
    np.testing.assert_allclose(item["loss"], expected_loss, rtol=1e-9, atol=1e-12)
    print(key, item["match"], item["loss"], flush=True)

    def predict():
        return fwd(*base)

    if args.derivatives == "none":
        return key, predict, None
    if args.derivatives == "reverse":
        deriv, item["ad_build"] = build(reverse, base)

        def gradient():
            return deriv(*base)
    else:
        directions = [jax.device_put(row) for row in np.eye(4)]
        deriv, item["ad_build"] = build(tangent, (*base, directions[0]))

        def gradient():
            points = [deriv(*base, step) for step in directions]
            return *points[0][:2], tuple(pt[2] for pt in points)

    ad = gradient()
    np.testing.assert_allclose(ad[0], result[0], rtol=1e-9, atol=1e-12)
    item["ad_match"] = verify_point(ad, expected, ref)
    grad = np.asarray(ad[-1])
    verify(grad.shape == (4,) and np.isfinite(grad).all(), "physical gradient")
    item.update(gradient=grad.tolist(), checks=finite_check(fwd, base, grad))
    print(key, item["gradient"], item["checks"], flush=True)
    return key, predict, gradient


def run(args):
    start, cpu = perf_counter(), process_time()
    proc, ident = runtime(args)
    import jax

    verify(args.repeats >= 3 and args.inner >= 1, "timing")
    args.output.mkdir(exist_ok=False, parents=True)
    report = dict(
        **identity(args),
        scripts=scripts(
            (
                *LIVE,
                "hybrid_pair",
                "hybrid_check",
                "hybrid_block",
                "retained_joint",
                "retained_joint_gradient",
                "paired_cost",
            )
        ),
        environment={
            k: os.getenv(k)
            for k in (
                "PJRT_NPROC",
                "XLA_FLAGS",
                "JAX_CPU_ENABLE_ASYNC_DISPATCH",
                "OMP_NUM_THREADS",
                "MKL_NUM_THREADS",
                "OPENBLAS_NUM_THREADS",
            )
        },
        scope=args.scope,
        derivatives=args.derivatives,
        remat=args.remat,
        arms={},
        repeats=args.repeats,
        inner=args.inner,
    )

    def save():
        report.update(
            wall_s=perf_counter() - start, cpu_s=process_time() - cpu, peak_mib=proc.memory_info().peak_wset / 2**20
        )
        write(args.output / "run.json", report)

    save()
    forward, gradients = {}, {}

    def add(path, active=False):
        if active:
            from .active_column import installed

            with installed() as traces:
                key, fwd, grad = prepare_arm(args, path, ident, report, active=True)
            verify(
                traces["active"] > 0
                and traces["module"] == traces["active"] == traces["dummy"]
                and traces["inactive"] == 5 * traces["active"],
                ("active trace", traces),
            )
            report["active_traces"] = traces
        else:
            key, fwd, grad = prepare_arm(args, path, ident, report)
        forward[key] = fwd
        if grad is not None:
            gradients[key] = grad
        save()
        jax.clear_caches()
        gc.collect()

    if args.active != "only":
        for path in args.windows:
            add(path)
    if args.active != "off":
        report["scripts"].update(scripts(("active_column",)))
        verify(args.active != "only" or len(args.windows) == 1, "single active control")
        add(args.windows[0], active=True)
    for name, group in (("forward", forward), ("loss_and_gradient", gradients)):
        if not group:
            continue
        for call in group.values():
            jax.block_until_ready(call())
        report[name] = paired(group, args.repeats, args.inner)
        save()
        print(name, report[name], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("root", "cache", "source", "output"):
        parser.add_argument("--" + flag, type=Path, required=True)
    parser.add_argument("--windows", nargs="+", type=Path, required=True)
    parser.add_argument("--scope", choices=["observations", "packet"], default="observations")
    parser.add_argument("--derivatives", choices=["none", "jvp", "reverse"], default="none")
    parser.add_argument("--active", choices=["off", "also", "only"], default="off")
    parser.add_argument("--cpu", type=int, default=12)
    parser.add_argument("--repeats", type=int, default=9)
    parser.add_argument("--inner", type=int, default=1)
    parser.add_argument("--remat", action="store_true")
    run(parser.parse_args())
