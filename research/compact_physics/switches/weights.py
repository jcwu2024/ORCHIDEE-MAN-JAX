"""Same-midnight day probes: wet-head bias versus four ecological parameter multipliers.

Use D7C only. There is no optimizer, no training or whole-trajectory loss here.
"""

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from research.monthly_coarse_graining import daily_fit, large_model, multisoil_cache, rooted_boundary
from research.monthly_coarse_graining import teacher50_store as store
from research.monthly_coarse_graining.delivery_capture import sha, verify

from .. import eco_case, experiment
from . import inputs, metrics, sweep

W, D = inputs.SITES
# One bias changes its layer over *all* 48 slots. Slot-specific evidence is in brackets.
CASES = {
    W: ((322, 11), (366, 11), (373, 10), (390, 7)),
    D: ((42, 7), (177, 10), (178, 10), (182, 9), (186, 9), (324, 9), (327, 9), (366, 9), (367, 6)),
}
STEPS = (0.01, 0.001, 0.0001, 1.0e-5, 1.0e-6, 1.0e-7, 1.0e-8)


def supervision(src, s, case):
    row, folder, use = src.binding(s)
    for module in (daily_fit, multisoil_cache):
        file = Path(module.__file__)
        digest = sha(file.read_bytes())
        verify(src.epoch["source"][file.stem] == src.fit["source"][file.stem] == digest, "target schema")
        src.record.setdefault("supervision_code", {})[file.stem] = digest
    root = folder / use["stages"]["labels"]
    r = store.sealed(root, row["labels_sha"])[0]
    block = root / "base/1965"
    b = store.sealed(block, r["arms"]["base"]["1965"]["report"])[0]
    f = block / "labels.npz"
    verify(sha(f.read_bytes()) == b["labels"], "D7 training labels")
    src.record["inputs"][s].update(physical_labels=row["labels_sha"], block=b["labels"])
    with np.load(f, allow_pickle=False) as z:
        fields = {k: z[k][: inputs.N] for k in multisoil_cache.TARGETS if k != "obs"}
    sample = daily_fit.sample(case.site, case.column, case.days, fields)
    return sample.target, sample.moisture, sample.roots


def bias(p, layer, amount):
    weights, offset = p["out"]
    return dict(p, out=(weights, offset.at[layer - 1].add(amount)))


def day(site, state, params, days, p, norm, truth, layer, delta):
    p = bias(p, layer, delta[-1])
    first = inputs.portion(large_model.encode(p, norm, days), 0)
    new, (daily, pred, x) = large_model.advance(
        site, state, params * (1.0 + delta[:4]), first, p, norm, signed=True, trace=True
    )
    target, m, roots = truth
    loss = rooted_boundary.losses(pred, target, norm, m, roots)
    return dict(
        obs=daily.obs,
        h=pred.end.humrel,
        wet=pred.wet,
        roots=new.roots,
        aux=loss,
        gpp=x.gpp,
        profile=pred.end.shumdiag,
        amount=pred.amount,
        gate=pred.logit,
        growth=pred.end.growth,
        memory=new.memory,
        soilhum=new.plant.soilhum_month,
        plant=new.plant.carbon,
        balance=daily.carbon.balance,
    )


def tangent(*args):
    return jax.jvp(lambda d: day(*args[:-1], d), (jnp.zeros(5),), (args[-1],))


def sample(invoke, label, values):
    def direct(d):
        return jax.device_get(invoke("day", day, label, *values, d))

    y = direct(np.zeros(5))
    rows = []
    for i, v in enumerate(np.eye(5)):
        primal, dy = jax.device_get(invoke("day_jvp", tangent, label, *values, v))
        samples = []
        for h in STEPS:
            a, b = (direct(sign * h * v) for sign in (-1.0, 1.0))
            diff = metrics.defect(y["obs"][None], dy["obs"][None], a["obs"][None], b["obs"][None], h)
            keep = dict(
                minus=a["obs"],
                plus=b["obs"],
                aux_minus=a["aux"],
                aux_plus=b["aux"],
                wet_changes=np.array([np.sum((z["wet"] > 0) != (y["wet"] > 0)) for z in (a, b)]),
                support_changes=np.array([np.sum((z["roots"] > 0) != (y["roots"] > 0)) for z in (a, b)]),
                h_max=np.array([abs(z["h"] - y["h"]).max() for z in (a, b)]),
                gpp_max=np.array([abs(z["gpp"] - y["gpp"]).max() for z in (a, b)]),
            )
            samples.append(dict(**keep, **diff))
        rows.append(dict(primal=primal["obs"], dy=dy, score=jax.tree.map(lambda *x: np.stack(x), *samples)))
    return dict(base=y, **jax.tree.map(lambda *x: np.stack(x), *rows))


def run(args, record):
    """Probe the real rooted_boundary.losses and daily fluxes on original D7C day starts."""
    src = inputs.Frozen(args.root, record)
    invoke = eco_case.execute(record)
    p, norm = src.weights()
    record.update(
        cases={},
        directions=record["params"] + ["out.bias[wet_layer]"],
        steps=list(STEPS),
        aux=list(rooted_boundary.TERMS),
    )
    for s in inputs.SITES:
        case = src.case(s)
        data = inputs.load(args, record, s)
        targets = supervision(src, s, case)
        for n, layer in CASES[s]:
            label = f"{s}_{n}"
            target = inputs.portion(targets, n - 1)
            values = eco_case.device(*sweep.window(case, data, n, 1), p, norm, target, np.int32(layer))
            out = sample(invoke, label, values)
            base, dy, score = out["base"], out["dy"], out["score"]
            ctrl = {
                k: eco_case.zero(base[k], data[j][n - 1])
                for k, j in (("obs", "daily.obs"), ("wet", "wet"), ("h", "h"), ("roots", "state.roots"))
            }
            verify(max(v["max_abs"] for v in ctrl.values()) < 1e-10, "same midnight")
            info = record["cases"][label] = dict(
                layer=layer,
                control=ctrl,
                eco_wet=float(abs(dy["wet"][:4]).max()),
                eco_gpp=float(abs(dy["gpp"][:4]).max()),
                eco_changes=int(score["wet_changes"][:4].sum()),
                eco_original=float(score["gap"][:4, 3:5].max()),
                bias_to_obs=float(abs(dy["obs"][4]).max()),
                bias_to_bce=dy["aux"][4, :2].tolist(),
                bias_to_other=float(abs(dy["aux"][4, 2:]).max()),
                bias_observed=float(max(abs(score[key][4] - base["obs"]).max() for key in ("minus", "plus"))),
            )
            print(label, info["bias_to_bce"], info["bias_observed"], flush=True)
            inputs.write(args.output, record, label, out)
    src.finish()


if __name__ == "__main__":
    experiment.execute(run, candidate=True)
