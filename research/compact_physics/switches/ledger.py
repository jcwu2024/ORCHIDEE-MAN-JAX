"""Separate the daily sign switch, the 80% hinge and reserve cancellation."""

import jax
import jax.numpy as jnp
import numpy as np

from research.monthly_coarse_graining import compact_carbon as cc
from research.monthly_coarse_graining import large_model, negative_gpp
from research.monthly_coarse_graining.delivery_capture import verify

from .. import eco_case, experiment
from . import brackets, inputs, metrics, readout, sweep


def original(site, old, params, days, p, norm):
    day = inputs.portion(large_model.encode(p, norm, days), 0)
    _, (row, y, x) = large_model.advance(site, old, params, day, p, norm, signed=True, trace=True)
    f = cc.CompactCarbonForcing(x.gpp, day.air.temp_air, y.end.growth, y.end.stempdiag, y.end.shumdiag)
    return row.obs, f


def ledger(plant, forcing, params, geometry, change):
    # Probe either one half-hour GPP (slot 41), or the slope multiplier, never both.
    f = forcing._replace(gpp=forcing.gpp.at[40].add(change[0]))
    q = params.at[1].multiply(1.0 + change[1])
    new, c = negative_gpp.carbon_step(plant, f, q, geometry)
    *_, a, b, _ = cc.fold(f, q[1], geometry.root_weights)
    parts = cc.maintenance_parts(plant.carbon[:12], a, b)
    stock, budget, _, _ = readout.budget(plant.carbon, c.gpp, parts, c.resource, q[2:])
    return dict(
        obs=jnp.stack((c.gpp, c.npp, c.agb, c.bgb, c.resp_maint, c.resp_growth)),
        amount=parts.sum(),
        draw=budget.draw,
        credit=budget.credit,
        allocation=budget.allocation,
        valid=c.valid,
        balance=c.balance,
        shadow=jnp.max(jnp.abs(stock - new.carbon)),
    )


def tangent(*args):
    return jax.jvp(lambda x: ledger(*args[:-2], x)["obs"], (args[-2],), (args[-1],))


def cancellation(data):
    """Read-only algebraic residual, under the verified single-reserve floor branch."""
    y = data["daily.obs"][1:]
    days = y[:, 0] == 0
    reserve = data["state.plant.carbon"][:-1, 7][days]
    # For zero income and demand > reserve, D - [FLOOR - (reserve - D)] = reserve - FLOOR.
    ref = reserve - cc.FLOOR
    err = y[days, 4] - ref
    return dict(
        count=int(days.sum()),
        max_abs=float(abs(err).max()),
        min_net=float(ref.min()),
        max_net=float(ref.max()),
        max_rel=float(abs(err / ref).max()),
    )


def run(args, record):
    """Nominal D7C d182 and d324, held dawn. Keep the signed carbon implementation unchanged."""
    src = inputs.Frozen(args.root, record)
    invoke = eco_case.execute(record)
    p, norm = src.weights()
    s = inputs.DRY
    case = src.case(s)
    data = inputs.load(args, record, s)
    steps = (1.0e-3, 1.0e-4, 1.0e-5, 1.0e-6, 1.0e-7, 1.0e-8)
    record.update(cases={}, steps=list(steps), cancellation=cancellation(data))
    for day in (182, 324):
        values = sweep.window(case, data, day, 1)
        y, forcing = invoke("direct", original, str(day), *eco_case.device(*values, p, norm))
        plant = values[1].plant
        args0 = eco_case.device(plant, forcing, case.params, case.site.geometry)
        direction = np.eye(2)[int(day == 324)]

        def evaluate(delta):
            z = jax.device_get(invoke("signed", ledger, f"{day}/{delta}", *args0, direction * delta))
            verify(bool(z["valid"]) and abs(z["balance"]) < 1e-8 and z["shadow"] < 1e-10, "signed budget")
            return z

        base = evaluate(0.0)
        info = record["cases"][str(day)] = dict(
            control=eco_case.zero(y, base["obs"]),
            prefix=eco_case.zero(y, data["daily.obs"][day - 1]),
            reserve=float(plant.carbon[7]),
            demand=float(base["amount"]),
        )
        verify(info["control"]["max_abs"] < 1e-10 and info["prefix"]["max_abs"] < 1e-10, "zero ledger")
        if day == 182:
            verify((np.asarray(forcing.gpp) == 0).all(), "naturally inactive")
            center = 0.0
            info["synthetic"] = "perturb only slot 41 in gC m-2"
        else:

            def margin(delta):
                z = evaluate(delta)
                return float(z["amount"] - 0.8 * z["obs"][0])

            lo, hi = brackets.locate(margin, lambda x: x > 0, 0.0, 0.05, count=41)
            center = (lo + hi) / 2.0
            info.update(bracket=[lo, hi], margin=[margin(lo), margin(hi)], multiplier=1.0 + center)
        center_value = evaluate(center)
        primal, jvp = jax.device_get(invoke("jvp", tangent, str(day), *args0, direction * center, direction))
        probes = []
        for h in steps:
            minus, plus = evaluate(center - h), evaluate(center + h)
            diff = metrics.defect(*(x[None] for x in (center_value["obs"], jvp, minus["obs"], plus["obs"])), h)
            probes.append(dict(minus=minus, plus=plus, **diff))
        results = jax.tree.map(lambda *x: np.stack(x), *probes)
        inputs.write(args.output, record, str(day), dict(base=base, center=center_value, primal=primal, probes=results))
        print(day, info, "NPP L/R", results["left"][-2, 1], results["right"][-2, 1], flush=True)
    src.finish()


if __name__ == "__main__":
    experiment.execute(run, candidate=True)
