"""Why day 177 can change the following day's layer 11 gate at site 319."""

import jax
import jax.numpy as jnp
import numpy as np

from research.monthly_coarse_graining import large_model
from research.monthly_coarse_graining.delivery_capture import verify

from .. import eco_case, experiment
from . import brackets, inputs, roots, sweep

DELTA = -0.0033
FRACTIONS = (1.0, 0.75, 0.5, 0.25, 0.10, 0.01, 0.001, 1.0e-4, 1.0e-6, 1.0e-8, 1.0e-10, 0.0)


def redistribution(weights, ratio):
    """One coordinate on the simplex. Positive ratios retain support exactly."""
    original = weights[9]
    return (weights * (1.0 + (1.0 - ratio) * original / (1.0 - original))).at[9].set(original * ratio)


def after(site, old, params, days, p, norm):
    return large_model.hybrid_continue(site, old, params, days, p, norm, signed=True, trace=False, remat=False)


def next_day(site, old, params, days, p, norm, ratio):
    day = inputs.portion(large_model.encode(p, norm, days), 0)

    def one(r):
        weights = redistribution(old.roots, r)
        state = old._replace(roots=weights)
        new, (d, y, x) = large_model.advance(site, state, params, day, p, norm, signed=True, trace=True)
        return dict(
            weights=weights,
            obs=d.obs,
            wet=y.wet,
            amount=y.amount,
            roots=y.roots,
            h=y.end.humrel,
            memory=new.memory,
            gpp=x.gpp,
            balance=d.carbon.balance,
        )

    return jax.jvp(one, (ratio,), (jnp.float64(1.0),))


def run(args, record):
    """One endogenous path and two separate synthetic controls, no composed interventions."""
    src = inputs.Frozen(args.root, record)
    invoke = eco_case.execute(record)
    p, norm = src.weights()
    s = inputs.DRY
    case = src.case(s)
    data = inputs.load(args, record, s)
    event = brackets.Event(s, 161, 178, 8, 11, DELTA)
    values = eco_case.device(*sweep.window(case, data, 161), p, norm)
    a, b = roots.intervention(invoke, "second", values, event, DELTA, data["wet"][177, 7, 10])
    verify(a["wet"][17, 7, 10] > 0 and b["used_wet"][17, 7, 10] < 0, "second gate")
    site, old, q, days = sweep.window(case, data, 161, 17)
    q = q * brackets.multiplier(DELTA)
    dawn, daily = invoke("prefix", after, "through 177", *eco_case.device(site, old, q, days, p, norm))
    verify(0.0 < float(dawn.roots[9]) < 1.0 and int(dawn.clock) == 177 * 48, "supported at d178")
    record.update(
        delta=DELTA,
        fractions=list(FRACTIONS),
        pre=eco_case.zero(daily.obs, a["obs"][:17]),
        second=brackets.impact(a, b, event),
    )
    args0 = eco_case.device(site, dawn, q, inputs.portion(case.days, slice(177, 178)), p, norm)

    def evaluate(r):
        out, dy = jax.device_get(invoke("one", next_day, str(r), *args0, np.float64(r)))
        verify(abs(out["balance"]) < 1.0e-8 and abs(out["weights"].sum() - 1.0) < 1.0e-10, "transition")
        return dict(y=out, tangent=dy)

    samples = [evaluate(x) for x in FRACTIONS]
    trials = jax.tree.map(lambda *x: np.stack(x), *samples)
    check = trials["y"]
    record.update(zero={k: eco_case.zero(check[k][0], a[k][17]) for k in ("obs", "h", "wet", "roots", "gpp", "memory")})
    verify(max(v["max_abs"] for v in record["zero"].values()) < 1.0e-10, "unchanged root weight")
    record["same_side"] = {}
    for h in (1.0e-4, 1.0e-5, 1.0e-6):
        left, right = [evaluate(x)["y"] for x in (1.0 - h, 1.0 + h)]
        record["same_side"][str(h)] = {
            k: float(eco_case.gap(trials["tangent"][k][0], (right[k] - left[k]) / (2 * h)).max())
            for k in ("wet", "obs", "gpp", "memory")
        }
    inputs.write(
        args.output,
        record,
        "cascade",
        dict(path=brackets.excerpt(a, event), second=brackets.excerpt(b, event), trials=trials, midnight=dawn),
    )
    print(check["wet"][:, 7, 10], check["obs"][:, 0], record["second"]["day"][:4], flush=True)
    src.finish()


if __name__ == "__main__":
    experiment.execute(run, candidate=True)
