"""Profile a multi-decade loss and its weight gradient without updating the pilot."""

import argparse
import json
import sys
import time
from pathlib import Path

from .delivery_capture import sha, verify
from .paired_cost import pin


def cuts(years, span):
    """Stop derivative flow at group boundaries. All groups share the forward trajectory."""
    import numpy as np

    verify(years > 0 and 0 < span <= years, "year groups")
    return (np.arange(years) > 0) & (np.arange(years) % span == 0)


def objective(w, initial, params, x, target, rms, barriers):
    import jax
    import jax.numpy as jnp

    from .autonomous import model, network

    def year(state, inputs):
        z, stop = inputs
        s = jnp.where(stop, jax.lax.stop_gradient(state), state)
        p = network(w, z[:, :-3], jnp)
        light, air, temp = z[:, -3:].T
        drivers = jnp.stack((p[:, 0] * light, air, temp + 3 * p[:, 2], p[:, 1], jnp.ones_like(air)), axis=1)
        y, _, end = model(s, params, drivers, jnp.ones(4))
        return end[0], y[:, :4]

    _, pred = jax.lax.scan(jax.checkpoint(year), initial, (x, barriers))
    pred = pred.reshape(-1, 4)
    return 0.5 * jnp.mean(((pred - target) / rms) ** 2), pred


def run(args):
    tic = time.perf_counter()
    proc = pin(args.cpu)
    import jax
    import numpy as np
    from jax.flatten_util import ravel_pytree

    from .audit_v6 import write_csv
    from .autonomous import encode, features, load_case, model
    from .autonomous_check import reference
    from .fast_assim import check

    verify(jax.config.x64_enabled and jax.default_backend() == "cpu", "x64 CPU")
    args.output.mkdir(parents=True, exist_ok=False)
    manifest = (args.root / "cases/run.json").read_bytes()
    meta = json.loads((args.root / "reference/run.json").read_bytes())
    path = args.root / "reference/weights.npz"
    verify(meta["cases"] == sha(manifest) and meta["weights"] == sha(path.read_bytes()), "input identity")
    with np.load(path, allow_pickle=False) as f:
        w = dict(f)
    verify(w["area_power"] == 1 and not w["resource_power"], "reference model")
    vec, restore = ravel_pytree({k: w[k] for k in ("w0", "b0", "w1", "b1", "w2", "b2")})

    def calc(v, *inputs):
        return objective(restore(v), *inputs)

    primal = jax.jit(calc)
    value_grad = jax.jit(jax.value_and_grad(calc, has_aux=True))
    direct = jax.jit(model)
    rows = []
    fd = []
    trials = []
    receipts = {}
    for key in ("359b", "109"):
        info = json.loads(manifest)["cases"][key]
        file = args.root / "cases" / (key + ".npz")
        verify(sha(file.read_bytes()) == info["case"], "case")
        case = load_case(file)
        years = len(case["co2"])
        verify(years == 43 and info["start"] == 1962, "time window")
        # Cross-check against the independent entry path before loading any targets.
        y = check(tuple(map(np.asarray, direct(case["initial"], case["params"], encode(case, w), np.ones(4)))))[:, :4]
        x, light, air, temp = features(case["weather"], case["co2"], case["env"])
        z = np.column_stack(((x - w["mu"]) / w["sd"], light, air, temp)).reshape(years, 365, -1)
        target = reference(args.packs / key, info)[:, :4]
        rms = np.sqrt(np.mean(target**2, axis=0))
        verify(np.all(rms > 0), "normalization")
        inputs = case["initial"], case["params"], z, target, rms
        receipts[key] = dict(case=info["case"], inputs=info["pack"], checks=info["checks"], rms=rms.tolist())

        def evaluate(span):
            (loss, pred), grad = value_grad(vec, *inputs, cuts(years, span))
            return float(loss), np.asarray(pred), np.asarray(grad)

        start = time.perf_counter()
        loss, pred, full = evaluate(years)
        receipts[key]["first_s"] = time.perf_counter() - start
        np.testing.assert_allclose(y, pred, rtol=0, atol=1e-8)
        norm = np.linalg.norm(full)
        verify(np.isfinite(norm) and norm > 0, "weight gradient")
        for span in (43, 10, 5, 1):
            elapsed = []
            for _ in range(3):
                start = time.perf_counter()
                v, a, g = evaluate(span)
                elapsed.append(time.perf_counter() - start)
            np.testing.assert_array_equal(pred, a)
            verify(v == loss and np.isfinite(g).all(), "same primal")
            verify(np.linalg.norm(g) > 0, "zero gradient")
            # All proposals are scored on the same uninterrupted 43-year trajectory.
            # Do not persist parameter changes or feed them to the next comparison.
            direction = -g / np.linalg.norm(g)
            for step in (1e-7, 1e-6, 1e-5, 1e-4, 1e-3):
                updated = float(primal(vec + step * direction, *inputs, cuts(years, years))[0])
                verify(np.isfinite(updated), "step loss")
                trials.append(
                    dict(
                        key=key,
                        span=span,
                        step=step,
                        before=loss,
                        after=updated,
                        change=updated - loss,
                        linear=step * (direction @ full),
                    )
                )
            rows.append(
                dict(
                    key=key,
                    years_per_gradient_group=span,
                    loss=v,
                    seconds=np.median(elapsed),
                    norm=np.linalg.norm(g),
                    cosine=g @ full / (np.linalg.norm(g) * norm),
                    relative_difference=np.linalg.norm(g - full) / norm,
                    projection_ratio=(g @ full) / (norm * norm),
                )
            )
        rng = np.random.default_rng(20261218)
        for label, d in (("gradient", full), ("random", rng.normal(size=full.size))):
            unit = d / np.linalg.norm(d)
            slope = unit @ full
            for step in (1e-5, 1e-6, 1e-7):
                ends = [float(primal(vec + sign * step * unit, *inputs, cuts(years, years))[0]) for sign in (1, -1)]
                central = (ends[0] - ends[1]) / (2 * step)
                fd.append(
                    dict(
                        key=key,
                        direction=label,
                        step=step,
                        reverse=slope,
                        central=central,
                        relative=abs(central - slope) / max(abs(slope), 1e-12),
                    )
                )
        print(key, round(loss, 8), rows[-4]["seconds"], rows[-1]["cosine"], flush=True)

    write_csv(args.output / "gradients.csv", rows)
    write_csv(args.output / "directions.csv", fd)
    write_csv(args.output / "trial_steps.csv", trials)
    sources = {
        p: sha(Path(__file__).with_name(p).read_bytes())
        for p in (
            "long_window_probe.py",
            "autonomous.py",
            "autonomous_check.py",
            "fast_assim.py",
            "feedback.py",
            "carbon_pilot.py",
        )
    }
    report = dict(
        command=sys.argv,
        sources=sources,
        python=sys.executable,
        jax=jax.__version__,
        weights=meta["weights"],
        n_weights=int(vec.size),
        cases=receipts,
        seconds=time.perf_counter() - tic,
        cpu_s=time.process_time(),
        peak_mib=proc.memory_info().peak_wset / 2**20,
    )
    (args.output / "run.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf8")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for arg in ("root", "packs", "output"):
        cli.add_argument("--" + arg, required=True, type=Path)
    cli.add_argument("--cpu", type=int, default=4)
    run(cli.parse_args())
