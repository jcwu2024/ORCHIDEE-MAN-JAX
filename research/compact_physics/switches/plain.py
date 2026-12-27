"""Cross-check observation effects on the original uninstrumented continuation."""

import jax
import jax.numpy as jnp
import numpy as np

from research.monthly_coarse_graining.delivery_capture import verify

from .. import eco_case, experiment
from . import inputs, metrics, readout, sweep


def predict(site, old, params, days, p, norm, q):
    return readout.ordinary(site, old, params * q, days, p, norm)


def directional(*args):
    return jax.jvp(lambda q: predict(*args[:-1], q), (jnp.ones(4),), (args[-1],))


def adjoint(*args):
    return jax.vjp(lambda q: predict(*args[:-1], q), jnp.ones(4))[1](args[-1])[0]


def archived(early):
    result = {}
    for mode in ("cold", "local"):
        begin = int(mode == "local")
        base = early[mode + "_base"]
        for i, param in enumerate(sweep.compact_run.PARAMS):
            key = mode + "_" + param
            dy = early[key + "_jvp"]
            gaps = []
            for n in (7, 28):
                for h in (1.0e-5, 1.0e-6):
                    a, b = early[key + f"_{h:g}"]
                    gaps.append(float(metrics.defect(*(x[begin:n] for x in (base, dy, a, b)), h)["gap"].max()))
            result[key] = dict(max_gap=max(gaps), dual=float(abs(dy[-1, 2] - early[mode + "_reverse"][i])))
    return result


def evaluate(invoke, values, label, steps):
    one = np.ones(4)

    def direct(tag, q):
        return np.asarray(invoke("plain", predict, label + "/" + tag, *values, q))

    base = direct("base", one)
    verify(eco_case.zero(base, direct("repeat", one))["bits_changed"] == 0, "repeated primal")
    # Four unit input directions; two dense signed cotangents and a terminal-stock projection.
    rng = np.random.default_rng(261218)
    w = np.vstack([rng.normal(size=(2, *base.shape)), np.zeros((1, *base.shape))])
    w[:2] /= np.linalg.norm(w[:2], axis=(1, 2))[:, None, None]
    w[2, -1, 2] = 1.0
    reverse = np.array([np.asarray(invoke("adjoint", adjoint, label, *values, vec)) for vec in w])
    trajectories = []
    for v in np.eye(4):
        primal, jvp = jax.device_get(invoke("directional", directional, label, *values, v))
        scores = []
        for h in steps:
            a, b = [direct(f"{v.argmax()}/{d}", one + d * v) for d in (-h, h)]
            scores.append(dict(minus=a, plus=b, **metrics.defect(base, jvp, a, b, h)))
        trajectories.append(dict(scores=jax.tree.map(lambda *x: np.stack(x), *scores), attached=primal, forward=jvp))
    stack = jax.tree.map(lambda *x: np.stack(x), *trajectories)
    projected = np.einsum("tij,dij->td", w, stack["forward"])
    verify(np.isfinite(reverse).all() and np.isfinite(projected).all(), "AD finite")
    return dict(base=base, dual=w, reverse=reverse, projected=projected, **stack)


def run(args, record):
    """Original JVP/VJP versus response masks. No smoothed or frozen gradients."""
    src = inputs.Frozen(args.root, record)
    invoke = eco_case.execute(record)
    p, norm = src.weights()
    record.update(windows={}, early=archived(src.early()))
    for s in inputs.SITES:
        case = src.case(s)
        data = inputs.load(args, record, s)
        for start in sweep.START[s]:
            label = f"{s}_{start}"
            values = eco_case.device(*sweep.window(case, data, start), p, norm)
            steps = list(sweep.STEPS)
            if (s, start) == (inputs.DRY, 161):
                steps.extend([0.0032, 0.0033, 0.004])
            if (s, start) == (inputs.DRY, 302):
                steps.extend([0.0173, 0.0174, 0.02])
            d = evaluate(invoke, values, label, steps)
            info = record["windows"][label] = dict(
                steps=steps,
                adjoint_abs=float(abs(d["reverse"] - d["projected"]).max()),
                attached_abs=float(abs(d["attached"] - d["base"]).max()),
                prefix=eco_case.zero(d["base"], data["daily.obs"][start - 1 : start + 27]),
                original_gap_max=d["scores"]["gap"][:, 4:6].max(axis=(0, 2)).tolist(),
            )
            inputs.write(args.output, record, label, d)
            print(label, info["adjoint_abs"], info["original_gap_max"], flush=True)
    src.finish()


if __name__ == "__main__":
    experiment.execute(run, candidate=True)
