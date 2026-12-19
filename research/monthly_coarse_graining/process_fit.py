"""Supervise GPP and leaf draw at fixed dawn states, off the autonomous path."""

import json
from pathlib import Path
from typing import NamedTuple

import numpy as np

from . import compact_package, daily_joint, shared_data, shared_fit
from . import projection_fit as pilot
from .delivery_capture import sha, verify
from .fit_water import scripts

SOURCES = tuple(dict.fromkeys(pilot.SOURCES + ("long_transition", "process_fit")))
CHECKS = SOURCES + ("rooted_span_check", "process_control")
PLAN = Path(__file__).with_name("V2_PROCESS_PLAN.md")
TERMS = ("common_canopy_gpp", "common_canopy_leaf_draw")
WEIGHT = 0.1
FLOOR = (0.25, 0.05)
RELATIVE = 0.15


class Dawn(NamedTuple):
    lai: object
    veget: object
    vcmax: object
    temp_growth: object
    inundation: object
    carbon: object
    resource: object


def labels(data, site, arm):
    """Keep labels outside model.integrate. Each intervention has its own reference dawns."""
    verify(arm in shared_fit.fit.FIT_ARMS, "training arm")
    c = data.case(site)
    params, z = shared_data.reference(data.folder, data.rows[site], c, arm)
    s = shared_fit.fit.sample(c.site, c.state, c.days, z)
    target = daily_joint.Target(z["obs"], s.target, s.moisture, s.roots)
    stock = np.concatenate((np.asarray(c.state.plant.carbon)[None], z["carbon"][:-1]))
    dawn = Dawn(*(z[k] for k in Dawn._fields[:5]), stock, z["carbon.resource"])
    return (c.site, c.state, params, c.days, target, dawn), z


def inlets(end, first_h, first_q):
    """Use the prior half-hour even at midnight and the first day of a new year."""
    import jax.numpy as jnp

    def shift(first, series):
        if series.ndim != 2 or series.shape[1] != 48 or not len(series):
            raise ValueError("complete half-hour series required")
        return jnp.concatenate((jnp.reshape(first, (1,)), series.ravel()[:-1])).reshape(series.shape)

    return end._replace(humrel=shift(first_h, end.humrel), qsurf=shift(first_q, end.qsurf))


def conditional(site, params, air, dawn, fields, *, trace=False):
    """Exact same-day evaluations. There is no carry between reference plants."""
    import jax
    import jax.numpy as jnp
    from jax.experimental import checkify

    from . import carbon_pilot, compact_carbon, daily_canopy

    def step(item):
        a, plant, f = item
        x = daily_canopy.evaluate(site, plant, a, plant.inundation, f.humrel, f.qsurf)
        forcing = compact_carbon.CompactCarbonForcing(x.gpp, a.temp_air, f.growth, f.stempdiag, f.shumdiag)
        gpp, _, _, _, _, above, roots, _ = compact_carbon.fold(forcing, params[1], site.geometry.root_weights)
        parts = compact_carbon.maintenance_parts(plant.carbon[:12], above, roots)
        inputs = jnp.concatenate((gpp[None], parts, plant.resource[None]))
        _, budget = carbon_pilot.day(plant.carbon, inputs, params[2:])
        values = jnp.stack((gpp, budget.draw[0]))
        return (values, x) if trace else values

    result = jax.lax.map(jax.checkpoint(step), (air, dawn, fields))
    values = result[0] if trace else result
    checkify.check(jnp.isfinite(values).all() & (values[:, 0] >= 0).all(), "invalid conditional daily budget")
    return result


def terms(values, gpp, draw):
    import jax.numpy as jnp
    from optax import huber_loss

    if gpp.ndim != 1 or gpp.shape != draw.shape or not len(gpp) or values.shape != (len(gpp), 2):
        raise ValueError("paired daily GPP and leaf draw")
    target = jnp.stack((gpp, draw), axis=1)
    scale = jnp.maximum(jnp.sqrt(jnp.mean(target**2, axis=0)), jnp.asarray(FLOOR))
    return huber_loss((values - target) / (RELATIVE * scale)).mean(axis=0)


def forward(p, norm, site, state, params, days, dawn):
    from . import rooted_model

    _, (daily, pred, _) = rooted_model.integrate(site, state, params, days, p, norm, trace=True, remat=True)
    fields = inlets(pred.end, state.fast.humrel, state.fast.qsurf)
    return daily, pred, conditional(site, params, days.air, dawn, fields)


def objective(p, norm, site, state, params, days, target, dawn, draw, *, weight=WEIGHT):
    import jax.numpy as jnp

    d, pred, values = forward(p, norm, site, state, params, days, dawn)
    loss, (parts, stats) = pilot.original(d, pred, target, norm)
    extra = terms(values, target.obs[:, 0], draw)
    return loss + weight * extra.mean(), (jnp.concatenate((parts, extra)), stats)


def receipt(folder, record):
    raw = (folder / "run.json").read_bytes()
    proof = json.loads(raw)
    complete = json.loads((folder / "complete.json").read_bytes())
    verify(sha(raw) == complete["run"] and proof["source"] == scripts(CHECKS), "process preflight changed")
    verify(proof["plan"] == sha(PLAN.read_bytes()), "process plan changed")
    for k in ("network", "physics", "starting", "roster", "arms", "days"):
        verify(proof[k] == record[k], "different process preflight: " + k)
    sites = [r["site"] for r in record["roster"]["rows"] if r["status"] == "admitted"]
    keys = {s + "/" + a for s in sites for a in record["arms"]}
    verify(set(proof["replay"]) == keys and all(r["passed"] for r in proof["replay"].values()), "physical replay")
    verify(proof["control"]["count"] == 34512 and proof["control"]["max_abs"] <= 1e-8, "gradient control")
    draws = compact_package.read_npz(folder / "draw.npz", proof["draw"])
    verify(set(draws) == keys and all(y.shape == (record["days"],) for y in draws.values()), "draw labels")
    return dict(mode="process", plan=proof["plan"], preflight=sha(raw), draw=proof["draw"], weight=WEIGHT), draws


def train(args):
    from . import rooted_boundary

    proc, record, data, begin, initial = pilot.matched(args)
    experiment, draws = receipt(args.preflight, record)
    record.update(
        kind="rooted_process_pilot",
        source=scripts(SOURCES),
        experiment=experiment,
        components=daily_joint.TERMS[:5] + rooted_boundary.TERMS + TERMS,
        summary=daily_joint.SUMMARY,
    )

    def get(site, arm):
        item, _ = labels(data, site, arm)
        return *item, draws[site + "/" + arm]

    def recheck():
        verify(receipt(args.preflight, record)[0] == experiment, "preflight changed")
        pilot.rooted_span.starting_receipt(args.fit, data.roster, record["network"])
        return shared_data.roster(args.panel, "train")

    tasks = list(shared_fit.steps(data, args.epochs, args.seed, args.batch))
    verify(len(tasks) == 292 and sum(len(keys) for _, keys in tasks) == 580, "training budget")
    shared_fit.train(
        args,
        proc,
        record,
        data,
        initial,
        get,
        objective,
        tasks,
        begin,
        sources=SOURCES,
        recheck=recheck,
        restore=rooted_boundary.restore,
        load_fit=rooted_boundary.load_fit,
    )


if __name__ == "__main__":
    cli = pilot.parser()
    cli.add_argument("--preflight", type=Path, required=True)
    train(cli.parse_args())
