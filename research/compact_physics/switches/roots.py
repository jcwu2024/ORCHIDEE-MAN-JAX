"""Check the smooth root normalization and the source-year reset independently."""

import jax
import jax.numpy as jnp
import numpy as np

from research.monthly_coarse_graining import large_model, root_replay
from research.monthly_coarse_graining.delivery_capture import verify

from .. import eco_case, experiment
from . import brackets, inputs, inventory, metrics, sweep


def normalization(wet, amount, before, after):
    """Local maximum absolute Jacobian entries, with the observed support fixed.

    On a live unsaturated input j, dr_i/da_j=(1{i=j}-r_i)/(.8*T).
    Since the other weights sum to 1-r_j the largest absolute entry in that
    column is its own diagonal. Report sigmoid attenuation separately.
    """
    pc = float(root_replay.PCENT)
    supported = (wet > 0) & (before != 0)
    selected = np.where(supported, np.minimum(1.0, amount / pc), 0.0)
    total = selected.sum(axis=-1)
    n = supported.sum(axis=-1)
    verify(not np.any(supported & (amount == pc)) and (amount > 0).all(), "interior amounts")
    active = supported & (amount < pc)
    jac = np.divide(1.0 - after, total[..., None] * pc, out=np.zeros_like(after), where=active)
    return n, total, jac, jac * amount * (1.0 - amount)


def inputs_at(data):
    before = np.concatenate((data["entering"][:, None, :], data["root_steps"][:, :-1]), axis=1)
    n, t, profile, raw = normalization(data["wet"], data["amount"], before, data["root_steps"])

    def point(arr, idx):
        return dict(value=float(arr[idx]), location=[int(x) + 1 for x in idx])

    def minimum(mask):
        return point(t, np.unravel_index(np.where(mask, t, np.inf).argmin(), t.shape))

    def maximum(arr):
        return point(arr, np.unravel_index(arr.argmax(), arr.shape))

    summary = dict(
        positive_min=minimum(n >= 1),
        multiple_min=minimum(n >= 2),
        profile=maximum(profile),
        raw=maximum(raw),
        all_dry=int((t == 0).sum()),
        one=int((n == 1).sum()),
        multi=int((n >= 2).sum()),
        single_max=float(abs(profile[n == 1]).max()) if np.any(n == 1) else None,
    )
    return before, summary


def substep(old, wet, amount, v, d):
    # A logit increment via the odds ratio, exact identity at d=0.
    def f(x):
        a = amount * (1.0 + jnp.expm1(x * v)) / (1.0 + amount * jnp.expm1(x * v))
        new, (h, g) = root_replay._step(old, jnp.where(wet > 0, a, 0.0))
        return jnp.concatenate((new, jnp.stack((h, g))))

    return jax.jvp(f, (d,), (jnp.ones_like(d),))


def local(invoke, data, s):
    before, info = inputs_at(data)
    tests = [info[key]["location"] for key in ("profile", "raw")]
    tests += (
        [[177, 44, 10], [185, 25, 9], [327, 40, 9], [327, 41, 9]] if s == inputs.DRY else [[322, 35, 11], [390, 28, 7]]
    )
    info["probes"] = []
    for d, t, k in tests:
        i, j, z = d - 1, t - 1, k - 1
        v = np.eye(11)[z]

        def call(x):
            values = (before[i, j], data["wet"][i, j], data["amount"][i, j], v, np.float64(x))
            return jax.device_get(invoke("substep", substep, f"{s}/{d}/{t}/{k}/{x}", *values))

        base, dy = call(0.0)
        control = eco_case.zero(base, np.r_[data["root_steps"][i, j], data["h"][i, j], data["growth"][i, j]])
        gaps = {}
        for h in (1.0e-3, 1.0e-5, 1.0e-6, 1.0e-7):
            a, b = (call(x)[0] for x in (-h, h))
            gaps[str(h)] = float(eco_case.gap(dy, (b - a) / (2 * h)).max())
        info["probes"].append(dict(at=[d, t, k], zero=control, tangent=dy.tolist(), gap=gaps))
    return info


def direction(site, state, params, days, p, norm, droot):
    day = inputs.portion(large_model.encode(p, norm, days), 0)

    def f(alpha):
        start = state._replace(roots=state.roots + alpha * droot)
        after, (row, pred, x) = large_model.advance(site, start, params, day, p, norm, signed=True, trace=True)
        return dict(obs=row.obs, roots=after.roots, memory=after.memory, wet=pred.wet, h=pred.end.humrel, gpp=x.gpp)

    return (*jax.jvp(f, (jnp.float64(0.0),), (jnp.float64(1.0),)), f(-1.0e-5), f(1.0e-5))


def year_control(invoke, case, data, p, norm):
    """Equal and opposite shifts in two live weights, preserving mass and support."""
    out = {}
    for day in (365, 366):
        values = sweep.window(case, data, day, 1)
        delta = np.eye(11)[1] - np.eye(11)[2]
        verify(np.min(values[1].roots[1:3]) > 1.0e-5, "interior weight transfer")
        y, jvp, a, b = jax.device_get(invoke("year", direction, str(day), *eco_case.device(*values, p, norm, delta)))
        out[str(day)] = dict(
            control=eco_case.zero(y["obs"], data["daily.obs"][day - 1]),
            tangent={k: float(abs(t).max()) for k, t in jvp.items()},
            opposite={k: eco_case.zero(a[k], b[k]) for k in jvp},
            gap={k: float(eco_case.gap(t, (b[k] - a[k]) / 2.0e-5).max()) for k, t in jvp.items()},
        )
    return out


def intervention(invoke, label, values, event, q, value):
    rows = []
    for enabled in (0, 1):
        opt = np.array([event.day, event.slot, event.layer, enabled], np.int32)
        y = jax.device_get(
            invoke("single", brackets.change_one, label, *values, brackets.multiplier(q), opt, np.float64(value))
        )
        inventory.checks(y)
        rows.append(y)
    zero, single = rows
    i = event.day - event.start
    verify(
        np.argwhere(zero["used_wet"][i] != single["used_wet"][i]).tolist() == [[event.slot - 1, event.layer - 1]],
        "one input",
    )
    verify(
        all(
            zero[k][: i + 1].tobytes() == single[k][: i + 1].tobytes() for k in ("memory", "wet", "amount", "lai", "vc")
        ),
        "same dawn",
    )
    return zero, single


def run(args, record):
    """Measure local conditioning, reset and mediated finite responses, without switching off a process."""
    src = inputs.Frozen(args.root, record)
    invoke = eco_case.execute(record)
    p, norm = src.weights()
    record.update(sites={}, isolated={})
    for s in inputs.SITES:
        case = src.case(s)
        data = inputs.load(args, record, s)
        site = record["sites"][s] = local(invoke, data, s)
        if s == inputs.WARM:
            site["year"] = year_control(invoke, case, data, p, norm)
        event = brackets.Event(s, 363, 365, 48, 9, 0.0)
        values = eco_case.device(*sweep.window(case, data, 363), p, norm)
        a, b = intervention(invoke, s, values, event, 0.0, -data["wet"][364, -1, 8])
        site.update(history=brackets.impact(a, b, event), control=eco_case.zero(data["daily.obs"][362:], a["obs"]))
        inputs.write(args.output, record, s, dict(base=brackets.excerpt(a, event), forced=brackets.excerpt(b, event)))
        if s != inputs.DRY:
            continue
        for label, deltas in (("dry_root", [-0.0033, -0.004]), ("last_lit", [0.0174, 0.02])):
            e = brackets.CASES[label]
            values = eco_case.device(*sweep.window(case, data, e.start), p, norm)
            for d in deltas:
                key = label + "_" + str(round(abs(d) * 1.0e4))
                source = data["wet"][e.day - 1, e.slot - 1, e.layer - 1]
                a, b = intervention(invoke, key, values, e, d, source)
                verify((a["wet"][e.day - e.start, e.slot - 1, e.layer - 1] > 0) != (source > 0), "actual crossing")
                other = np.asarray(
                    invoke(
                        "plain",
                        sweep.readout.ordinary,
                        key,
                        values[0],
                        values[1],
                        values[2] * brackets.multiplier(-d),
                        *values[3:],
                    )
                )
                plain = np.asarray(
                    invoke(
                        "plain",
                        sweep.readout.ordinary,
                        key,
                        values[0],
                        values[1],
                        values[2] * brackets.multiplier(d),
                        *values[3:],
                    )
                )
                restore = metrics.score((b["obs"] - other) / (2 * d))
                natural = metrics.score((plain - other) / (2 * d))
                record["isolated"][key] = dict(
                    delta=d,
                    control=eco_case.zero(plain, a["obs"]),
                    natural=natural.tolist(),
                    counterfactual=restore.tolist(),
                    impact=brackets.impact(a, b, e),
                )
                inputs.write(
                    args.output,
                    record,
                    key,
                    dict(side=brackets.excerpt(a, e), forced=brackets.excerpt(b, e), opposite=other, plain=plain),
                )
                print(key, natural[2:4], restore[2:4], flush=True)
    src.finish()


if __name__ == "__main__":
    experiment.execute(run, candidate=True)
