"""Separate actual ecological crossings from causal, single-input counterfactuals."""

from typing import NamedTuple
from unittest.mock import patch

import jax
import jax.numpy as jnp
import numpy as np

from jax_orchidee.sechiba import diffuco as df
from research.monthly_coarse_graining import large_model, rooted_boundary
from research.monthly_coarse_graining.delivery_capture import verify

from .. import eco_case, experiment
from . import inputs, inventory, metrics, readout, sweep


class Event(NamedTuple):
    site: str
    start: int
    day: int
    slot: int
    layer: int
    delta: float

    @property
    def kind(self):
        return "wet" if self.slot else "lai" if self.layer else "cap"


W, D = inputs.SITES
CASES = {
    "warm_deep": Event(W, 305, 322, 35, 11, -0.05),
    "dry_root": Event(D, 161, 177, 44, 10, -0.01),
    "dry_early": Event(D, 161, 174, 38, 11, 0.05),
    "dry_weak": Event(D, 161, 178, 34, 10, 0.001),
    "last_dark": Event(D, 302, 327, 25, 9, 0.01),
    "last_lit": Event(D, 302, 327, 40, 9, 0.05),
    "last_extra": Event(D, 302, 327, 41, 9, -0.01),
    "warm_leaf": Event(W, 350, 373, 0, 10, 0.01),
    "dry_leaf": Event(D, 16, 42, 0, 7, -0.01),
    "dry_cap": Event(D, 302, 324, 0, 0, -0.01),
    "reset": Event(D, 346, 367, 2, 6, -0.05),
}


def target(a, event, table):
    i = event.day - event.start
    if event.kind == "wet":
        return float(a["wet"][i, event.slot - 1, event.layer - 1])
    if event.kind == "lai":
        return float(a["lai"][i] - table[event.layer - 1])
    return float(a["demand"][i] - 0.8 * a["obs"][i, 0])


def locate(fn, positive, start, stop, count=30):
    """Bracket one change of the specified sign. Never infer global monotonicity."""
    a, b = sorted([float(start), float(stop)])
    left = positive(fn(a))
    if left == positive(fn(b)):
        raise ValueError("no bracket")
    for _ in range(count):
        mid = (a + b) * 0.5
        if left == positive(fn(mid)):
            a = mid
        else:
            b = mid
    return a, b


def change_one(site, old, params, days, p, norm, q, options, value):
    """Controlled *inputs* only. Unchanged predictor, all checks and future state updates kept.

    options = absolute source day, slot (zero for canopy LAI), layer, enabled.
    Wet is changed before uptake. LAI is changed only at the C3 layer integral,
    not in the plant state, activity test, vegetation fraction or net features.
    """
    when, slot, layer, enabled = options
    uptake = rooted_boundary.uptake
    canopy = df.diffuco_c3_canopy_layer_integrals

    def step(state, day):
        trigger = (day.end_clock == 48 * when) & (enabled != 0)

        def layer_input(entering, wet, amount):
            pick = (jnp.arange(48)[:, None] == slot - 1) & (jnp.arange(11)[None, :] == layer - 1)
            return uptake(entering, jnp.where(trigger & pick, value, wet), amount)

        def leaf_input(**kw):
            kw["lai"] = jnp.where(trigger & (slot == 0) & kw["assimilate"], value, kw["lai"])
            return canopy(**kw)

        with (
            patch.object(rooted_boundary, "uptake", layer_input),
            patch.object(df, "diffuco_c3_canopy_layer_integrals", leaf_input),
        ):
            after, a = readout.observe(site, state, params * q, day, p, norm)
        # Report the unmodified predictor output and the actually supplied signal separately.
        pick = (jnp.arange(48)[:, None] == slot - 1) & (jnp.arange(11)[None, :] == layer - 1)
        a["used_wet"] = jnp.where(trigger & pick, value, a["wet"])
        a["memory"] = after.memory
        a["plant"] = after.plant.carbon
        a["soilhum"] = after.plant.soilhum_month
        return after, a

    return jax.lax.scan(step, old, large_model.encode(p, norm, days))[1]


def excerpt(a, event):
    i = event.day - event.start
    t = max(0, event.slot - 1)
    z = max(0, event.layer - 1)
    return dict(
        obs=a["obs"],
        roots=a["roots"],
        gate=a["gate"],
        h=a["h"],
        growth=a["growth"],
        active=a["active"],
        gpp=a["gpp"],
        lai=a["lai"],
        vc=a["vc"],
        wet=a["wet"][:, t, z],
        amount=a["amount"][:, t, z],
        amount_row=a["amount"][i],
        wet_row=a["wet"][i],
        layer_count=a["calculate"].sum(axis=2),
        demand=a["demand"],
        debit=a["debit"],
        credit=a["credit"],
        resource=a["resource"],
        balance=a["balance"],
        inundation=a["inundation"],
        **{k: a[k] for k in ("used_wet", "plant", "memory", "soilhum") if k in a},
    )


def masks(a):
    return inventory.events({**a, "wet": a.get("used_wet", a["wet"])})


def impact(a, b, event):
    i = event.day - event.start
    diff = b["obs"] - a["obs"]
    return dict(
        day=diff[i].tolist(),
        score=metrics.score(diff).tolist(),
        peak=abs(diff).max(axis=0).tolist(),
        h_peak=float(abs(b["h"] - a["h"]).max()),
        root_peak=float(abs(b["roots"] - a["roots"]).max()),
        changes=metrics.changes(masks(a), masks(b)),
    )


def multiplier(delta):
    return np.array([1.0 + delta, 1.0, 1.0, 1.0])


def measure(invoke, values, label, event):
    table = np.asarray(values[0].exchange.parameters["lai_light"].laitab)
    info = dict(event=event._asdict(), kind=event.kind)
    outputs = {}

    def run(delta):
        a = jax.device_get(invoke("events", sweep.component, f"{label}/{delta:.15g}", *values, multiplier(delta)))
        inventory.checks(a)
        return a

    def margin(a):
        return target(a, event, table)

    left, right = locate(
        lambda x: margin(run(x)), (lambda x: x >= 0) if event.kind == "lai" else (lambda x: x > 0), 0.0, event.delta
    )
    lo, hi = run(left), run(right)
    ref, side = run(0.0), run(event.delta)
    outputs.update(lo=excerpt(lo, event), hi=excerpt(hi, event), base=excerpt(ref, event), side=excerpt(side, event))
    info.update(bracket=[left, right], margin=[margin(x) for x in (ref, side, lo, hi)], jump=impact(lo, hi, event))
    if event.kind == "cap":
        return outputs, info

    def change(tag, delta, before, other):
        def call(enable):
            opt = np.array([event.day, event.slot, event.layer, int(enable)], dtype=np.int32)
            value = margin(other) + (float(table[event.layer - 1]) if event.kind == "lai" else 0.0)
            a = jax.device_get(
                invoke(
                    "single",
                    change_one,
                    label + "/" + tag + "/" + str(enable),
                    *values,
                    multiplier(delta),
                    opt,
                    np.float64(value),
                )
            )
            inventory.checks(a)
            return a

        zero, single = call(False), call(True)
        control = {k: eco_case.zero(before[k], zero[k]) for k in ("obs", "h", "wet", "gpp", "roots")}
        verify(
            max(x["max_abs"] for x in control.values()) < 1e-10 and not metrics.changes(masks(before), masks(zero)),
            "instrumentation",
        )
        i = event.day - event.start
        changed = np.argwhere(single["used_wet"][i] != zero["used_wet"][i])
        expected = [[event.slot - 1, event.layer - 1]] if event.kind == "wet" else []
        verify(changed.tolist() == expected, "one intervention")
        for k in ("obs", "h", "gpp", "roots", "memory", "plant", "used_wet", "amount"):
            verify(single[k][:i].tobytes() == zero[k][:i].tobytes(), "same prehistory")
        for k in ("wet", "amount", "memory", "lai", "vc", "inundation"):
            verify(single[k][i].tobytes() == zero[k][i].tobytes(), "same decoded inputs")
        info[tag] = dict(
            control=control,
            impact=impact(zero, single, event),
            remaining=impact(single, other, event)["peak"],
            memory_peak=float(abs(single["memory"] - zero["memory"]).max()),
            soilhum_peak=float(abs(single["soilhum"] - zero["soilhum"]).max()),
        )
        outputs[tag + "_zero"] = excerpt(zero, event)
        outputs[tag] = excerpt(single, event)

    change("bridge", left, lo, hi)
    change("reverse", event.delta, side, ref)
    change("nominal", 0.0, ref, side)
    return outputs, info


def run(args, record):
    """Bracket observed events under VCMAX25, then isolate one consumed input per replay."""
    src = inputs.Frozen(args.root, record)
    invoke = eco_case.execute(record)
    p, norm = src.weights()
    record.update(events={}, width=sweep.WIDTH)
    for s in inputs.SITES:
        case = src.case(s)
        data = inputs.load(args, record, s)
        for label, event in CASES.items():
            if event.site != s:
                continue
            values = eco_case.device(*sweep.window(case, data, event.start), p, norm)
            fields, info = measure(invoke, values, label, event)
            inputs.write(args.output, record, label, fields)
            record["events"][label] = info
            print(label, info["bracket"], info["margin"][-2:], info["jump"]["score"][:4], flush=True)
    src.finish()


if __name__ == "__main__":
    experiment.execute(run, candidate=True)
