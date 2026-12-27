"""Four ecological multipliers on short autonomous D7C continuations."""

import csv

import jax
import jax.numpy as jnp
import numpy as np

from research.monthly_coarse_graining import compact_run
from research.monthly_coarse_graining.delivery_capture import sha, verify

from .. import eco_case, experiment
from . import inputs, inventory, metrics, readout

# Chosen from nominal events; these are diagnostics, not a new acceptance panel.
START = {inputs.WARM: (34, 305, 350, 363), inputs.DRY: (16, 161, 302, 346, 363)}
STEPS = (0.05, 0.01, 0.001, 0.0001, 1.0e-5, 1.0e-6, 1.0e-7, 1.0e-8)
WIDTH = 28


def window(case, data, start, count=WIDTH):
    verify(1 < start and 0 < count <= WIDTH and start + count - 1 <= len(case.days.end_clock), "short living window")
    days = compact_run.interval(case.days, 48 * (start - 1), start - 1, count)
    return case.site, inputs.restore(data, start - 1), case.params, days


def component(site, old, params, days, p, norm, q):
    return readout.local(site, old, params * q, days, p, norm)


def tangent(site, old, params, days, p, norm, direction):
    def f(q):
        y = component(site, old, params, days, p, norm, q)
        return {
            k: y[k] for k in ("obs", "wet", "amount", "h", "growth", "lai", "demand", "age", "inundation", "resource")
        }

    return jax.jvp(f, (jnp.ones_like(direction),), (direction,))


def sweep(invoke, record, label, values, expected, writer):
    one = np.ones(4)
    plain = np.asarray(invoke("ordinary", readout.ordinary, label, *values))

    def forward(tag, q):
        row = jax.device_get(invoke("events", component, tag, *values, q))
        inventory.checks(row)
        return row

    a = forward(label, one)
    verify(np.max(abs(a["obs"] - expected)) < 1e-9, "midnight continuation")
    nominal = inventory.events(a)
    control = dict(plain=eco_case.zero(plain, a["obs"]), prefix=eco_case.zero(expected, a["obs"]))
    verify(control["plain"]["max_abs"] < 1e-10, "ordinary control")
    rows = {}
    matrices = []
    directions = []
    for axis, (name, v) in enumerate(zip(compact_run.PARAMS, np.eye(4), strict=True)):
        probe = label + "/" + name
        primal, jvp = jax.device_get(invoke("tangent", tangent, probe, *values, v))
        directions.append(jvp)
        info = rows[name] = dict(control=eco_case.zero(primal["obs"], a["obs"]), steps={})
        for h in STEPS:
            sides = []
            masks = []
            for sign in (-1, 1):
                y = forward(f"{probe}/{sign * h}", one + v * (sign * h))
                changes = metrics.changes(nominal, inventory.events(y))
                for change in changes:
                    i, *coord = change["first"]
                    writer.writerow(
                        (
                            label,
                            name,
                            h,
                            sign,
                            change["mask"],
                            change["total"],
                            i,
                            *(coord + [0] * (2 - len(coord))),
                            change["base"],
                            change["side"],
                        )
                    )
                masks.extend(d["mask"] for d in changes)
                sides.append(y["obs"])
            minus, plus = sides
            d = metrics.defect(a["obs"], jvp["obs"], minus, plus, h)
            info["steps"][str(h)] = dict(
                gap=float(d["gap"].max()), daily=float(d["daily_max"].max()), changed=sorted(set(masks))
            )
            matrices.append(dict(**d, minus=minus, plus=plus))
    d = jax.tree.map(lambda *v: np.stack(v).reshape((4, len(STEPS)) + v[0].shape), *matrices)
    deriv = jax.tree.map(lambda *v: np.stack(v), *directions)
    order, valid = zip(*(metrics.orders(STEPS, t) for t in d["remainder"]), strict=True)
    record["windows"][label] = dict(control=control, axes=rows)
    print(label, control, "orig", d["gap"][:, 4:6].max(axis=(0, 2)), "largest", d["gap"][:, 0].max(), flush=True)
    return dict(base=a["obs"], tangent=deriv, order=np.stack(order), valid=np.stack(valid), **d)


def run(args, record):
    """Unmodified ecological AD and FD, reset only once per short window."""
    src = inputs.Frozen(args.root, record)
    invoke = eco_case.execute(record)
    p, norm = src.weights()
    record.update(
        windows={}, width=WIDTH, steps=list(STEPS), original=list(eco_case.spec(inputs.WARM)[0]["original_h"])
    )
    report = args.output / "events.tsv"
    with report.open("x", encoding="utf8", newline="") as stream:
        writer = csv.writer(stream, delimiter="\t", lineterminator="\n")
        writer.writerow("site_start parameter h sign mask total first_offset1 slot_or_index layer base side".split())
        for s in inputs.SITES:
            case = src.case(s)
            data = inputs.load(args, record, s)
            for start in START[s]:
                label = f"{s}_{start}"
                expected = data["daily.obs"][start - 1 : start - 1 + WIDTH]
                values = eco_case.device(*window(case, data, start), p, norm)
                fields = sweep(invoke, record, label, values, expected, writer)
                inputs.write(args.output, record, label, fields)
    record["events"] = sha(report.read_bytes())
    src.finish()


if __name__ == "__main__":
    experiment.execute(run, candidate=True)
