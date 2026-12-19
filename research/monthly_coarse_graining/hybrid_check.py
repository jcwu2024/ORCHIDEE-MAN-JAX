"""Check compiled live predictions, physical sensitivities and a decoder-weight step.

The differentiable window starts after day one, from the saved hybrid state.
Teacher data enter only the scalar diagnostic objective. Parameter scales
are applied to the original STOMATE fields from day two on, with ARJV fixed.
"""

import argparse
import json
import pickle
from pathlib import Path
from time import perf_counter, process_time

from .delivery_capture import digest_state, sha, verify
from .fit_horizon import write
from .fit_water import identity, scripts
from .hybrid_window import LIVE, weights
from .memory_inputs import runtime
from .paired_cost import paired


def read_window(path, ident):
    """Use only a trusted, locally created hybrid_window artifact."""
    data = (path / "run.json").read_bytes()
    info = json.loads(data)
    verify(info["runtime"]["source_sha256"] == ident["source_sha256"], "physical package")
    verify(info["runtime"]["packages"]["jax"] == ident["packages"]["jax"], "JAX version")
    verify(info["vcmax_scale"] == 1, "ordinary window required")
    raw = (path / "days.jsonl").read_bytes()
    verify(info["daily"] == sha(raw), "window ledger")
    rows = [json.loads(row) for row in raw.splitlines()]
    verify(len(rows) == info["days"] >= 2, "window length")
    verify(all(r["day"] == i and r["clock"] == info["clock"] + i * 48 for i, r in enumerate(rows, 1)), "clock")
    verify(sha((path / "used_run.def").read_bytes()) == info["deck_sha256"], "window deck")
    bundle = (path / "window.pkl").read_bytes()
    verify(sha(bundle) == info["packet_sha"], "window packets")
    cfg, context, first, final = pickle.loads(bundle)
    for packet, row in ((first, rows[0]), (final, rows[-1])):
        verify(digest_state(packet) == row["state_sha256"], "packet digest")
        verify(int(packet.source_clock_runtime.last_applied_istp) == row["clock"], "packet clock")
    if info["name"] == "control":
        p = norm = None
    else:
        (p, norm), digest, physics = weights(Path(info["fit"]), info["name"])
        verify(digest == info["weights"] and physics == info["physics"], "window weights")
    return info, rows, cfg, context, first, final, p, norm, sha(data)


def align_endpoint(first, last):
    """Compare by component and field name, with the scan's day-one layout.

    The ordinary daily packet inserts the 123 STOMATE fields in a
    different order after the first day. Require the same keys and
    provenance, then use the exact order of the compiled carry.
    """
    verify(set(first.components) == set(last.components), "endpoint components")
    values = []
    for c in first.components:
        fields = last.component_fields(c)
        verify(set(first.component_fields(c)) == set(fields), "endpoint fields " + c)
        verify(first.component_provenance(c) == last.component_provenance(c), "endpoint provenance " + c)
        values.append(tuple(fields[k] for k in first.component_fields(c)))
    return type(first)(last.tstep, tuple(values), first.spec, last.source_clock_runtime)


def labels(source, info, fields):
    import numpy as np

    folder = source / (info["site"] + "-boundary")
    raw = (folder / "days.jsonl").read_bytes()
    meta = json.loads((folder / "run.json").read_bytes())
    verify(sha(raw) == meta["daily"] and meta["physics"] == info["physics"], "labels")
    for a, b in (
        ("checkpoint", "checkpoint_sha256"),
        ("forcing_sha", "forcing_sha256"),
        ("deck_sha256", "deck_sha256"),
        ("year", "year"),
        ("clock", "initial_clock"),
    ):
        verify(info[a] == meta[b], "label pair " + a)
    rows = [json.loads(r) for r in raw.splitlines()][1 : info["days"]]
    verify(len(rows) == info["days"] - 1, "label days")
    verify(all(r["day"] == i and r["clock"] == info["clock"] + i * 48 for i, r in enumerate(rows, 2)), "labels clock")
    return np.array([[r[k] for k in fields] for r in rows]), sha(raw)


def build(fn, inputs):
    import jax
    from jax.experimental import checkify

    start, work = perf_counter(), process_time()
    trace = jax.jit(checkify.checkify(fn)).lower(*inputs)
    lower = perf_counter() - start
    print("lowered", fn.__name__, lower, flush=True)
    compiled = trace.compile()
    resource = compiled.memory_analysis()
    meta = dict(
        lower_s=lower,
        compile_s=perf_counter() - start - lower,
        prepare_cpu_s=process_time() - work,
        temp_bytes=resource.temp_size_in_bytes,
        argument_bytes=resource.argument_size_in_bytes,
        output_bytes=resource.output_size_in_bytes,
    )
    print("compiled", fn.__name__, meta, flush=True)

    def run(*args):
        e, result = compiled(*args)
        e.throw()
        return jax.block_until_ready(result)

    return run, meta


def directions(p):
    import jax
    import numpy as np

    from .retained_joint_gradient import PARAMETERS

    zero = jax.tree.map(np.zeros_like, p)
    for i, label in enumerate(PARAMETERS):
        yield label, zero, np.eye(4)[i]
    if p is not None:
        rng = np.random.default_rng(13579)
        x = jax.tree.map(lambda w: rng.normal(size=w.shape) / np.sqrt(w.size), p)
        yield "network", x, np.zeros(4)


def offset(p, dp, h):
    import jax

    return jax.tree.map(lambda a, b: a + h * b, p, dp)


def gap(value, fd):
    import numpy as np

    return float(np.linalg.norm(value - fd) / max(np.linalg.norm(value), np.linalg.norm(fd), 1e-12))


def jvp_function(evaluate):
    import jax

    def derivative(p, q, norm, data, target, scale, dp, dq):
        def query(x, y):
            value, (state, obs) = evaluate(x, y, norm, data, target, scale)
            return (value, obs), state

        return jax.jvp(query, (p, q), (dp, dq), has_aux=True)

    return derivative


def reverse_function(evaluate):
    import jax
    import optax

    def update(p, q, norm, data, target, scale, rate):
        (value, aux), (gp, gq) = jax.value_and_grad(evaluate, argnums=(0, 1), has_aux=True)(
            p, q, norm, data, target, scale
        )
        gnorm = optax.global_norm(gp)
        new = jax.tree.map(lambda x, g: x - rate * g / (1.0 + gnorm), p, gp)
        return value, aux, gp, gq, gnorm, new

    return update


def run(args):
    start = perf_counter()
    proc, ident = runtime(args)
    import jax
    import numpy as np

    from jax_orchidee.driver import orchestration as d

    from .hybrid_block import OBSERVABLES, admit, evaluator, objective
    from .retained_joint import state_comparison

    meta, rows, cfg, context, first, final, p, norm, window_sha = read_window(args.window, ident)
    verify(args.repeats > 0 and args.rate > 0, "timing and learning rate")
    args.output.mkdir(parents=True, exist_ok=False)
    data, options = admit(cfg, context, first, meta["year"], meta["days"] - 1)
    target, label_hash = labels(args.source, meta, OBSERVABLES)
    # Fixed engineering test scales, not observation uncertainty for assimilation.
    scale = np.array([1.0, 1.0, 10.0, 10.0, 1.0, 1.0])
    base = jax.block_until_ready(jax.device_put((p, np.ones(4), norm, data, target, scale)))
    truth = np.array([[r[k] for k in OBSERVABLES] for r in rows[1:]])
    ref = align_endpoint(data.state, d.fast_state_from_previous_packet(final))
    report = dict(
        **identity(args),
        window=window_sha,
        label_ledger=label_hash,
        mode=args.mode,
        remat=args.remat,
        scripts=scripts((*LIVE, "hybrid_block", "hybrid_check", "retained_joint", "retained_joint_gradient")),
        initial=rows[0]["state_sha256"],
        site=meta["site"],
        name=meta["name"],
        year=meta["year"],
        fields=OBSERVABLES,
        target=target.tolist(),
        scale=scale.tolist(),
        days=len(target),
        results={},
    )
    verify(report["physics"] == meta["physics"], "control physics")

    def save():
        report.update(
            wall_s=perf_counter() - start, cpu_s=process_time(), peak_mib=proc.memory_info().peak_wset / 2**20
        )
        write(args.output / "run.json", report)

    def compare(last, obs):
        verify(int(last.tstep) == int(ref.tstep), "end local step")
        verify(int(last.source_clock_runtime.last_applied_istp) == rows[-1]["clock"], "end clock")
        np.testing.assert_allclose(obs, truth, rtol=1e-10, atol=1e-7)
        return dict(**state_comparison((last,), ref), obs_max=float(abs(np.asarray(obs) - truth).max()))

    save()
    evaluate = objective(evaluator(cfg, options, remat=args.remat))
    f, report["forward_build"] = build(evaluate, base)
    value, (end, obs) = f(*base)
    report["forward"] = dict(value=float(value), obs=obs.tolist(), match=compare(end, obs))
    print("forward", report["forward"]["match"], "loss", float(value), flush=True)
    calls = {"forward": lambda: f(*base)}
    report["baseline_time"] = paired(calls, args.repeats)
    save()
    if args.mode == "forward":
        return
    tangents = list(directions(p))
    if args.mode == "jvp":
        fn, report["ad_build"] = build(jvp_function(evaluate), (*base, *tangents[0][1:]))
        calls["one_jvp"] = lambda: fn(*base, *tangents[0][1:])
    else:
        verify(p is not None, "weight update requires learned model")
        fn, report["ad_build"] = build(reverse_function(evaluate), (*base, args.rate))
        calls["weight_and_parameter_grad_step"] = lambda: fn(*base, args.rate)
        v, (last, y), gp, gq, gnorm, new = fn(*base, args.rate)
        report["reverse_match"] = compare(last, y)
        np.testing.assert_allclose(value, v, rtol=1e-9, atol=1e-12)
        verify(np.isfinite(gq).all() and np.isfinite(gnorm) and gnorm > 0, "invalid gradient")
        updated = f(new, *base[1:])[0]
        report["update"] = dict(weight_norm=float(gnorm), parameters=gq.tolist(), rate=args.rate, after=float(updated))
        np.savez_compressed(args.output / "step.npz", *jax.tree.leaves((new, norm)))
        report["update"]["checkpoint"] = sha((args.output / "step.npz").read_bytes())
    save()
    for label, dp, dq in tangents:
        if args.mode == "jvp":
            (v, y), (deriv, dy), last = fn(*base, dp, dq)
            np.testing.assert_allclose(value, v, rtol=1e-9, atol=1e-12)
            record = dict(match=compare(last, y))
            verify(np.isfinite(dy).all(), "nonfinite JVP")
            record["metrics"] = np.asarray(dy).tolist()
        else:
            deriv = float(gq @ dq) + sum(
                float(np.vdot(g, v)) for g, v in zip(jax.tree.leaves(gp), jax.tree.leaves(dp), strict=True)
            )
            record = {}
        verify(np.isfinite(deriv), "nonfinite gradient")
        record.update(ad=float(deriv), differences=[])
        for h in (1e-4, 1e-5, 1e-6):

            def shifted(sign):
                return f(offset(base[0], dp, h * sign), base[1] + h * sign * dq, *base[2:])

            hi, (_, plus) = shifted(1)
            lo, (_, minus) = shifted(-1)
            fd = float((hi - lo) / (2 * h))
            item = dict(
                h=h, fd=fd, left=float((value - lo) / h), right=float((hi - value) / h), gap=gap(float(deriv), fd)
            )
            if args.mode == "jvp":
                dfd = np.asarray((plus - minus) / (2 * h))
                item.update(metrics=dfd.tolist(), metrics_gap=gap(np.asarray(dy), dfd))
            record["differences"].append(item)
        record["best_gap"] = min(r["gap"] for r in record["differences"])
        report["results"][label] = record
        print(label, record["ad"], record["best_gap"], flush=True)
        save()
    report["timing"] = paired(calls, args.repeats)
    save()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("root", "cache", "window", "output", "source"):
        parser.add_argument("--" + flag, type=Path, required=True)
    parser.add_argument("--cpu", type=int, default=10)
    parser.add_argument("--mode", choices=("forward", "jvp", "reverse"), default="forward")
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--remat", action="store_true")
    parser.add_argument("--rate", type=float, default=0.001)
    run(parser.parse_args())
