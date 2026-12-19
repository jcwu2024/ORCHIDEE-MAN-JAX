"""Fit the self-running daily interception and mineral column hybrid.

Only the discharge curve initialization uses observed end stores, and only
on the complete training trajectories. The recurrence uses its own values
from the very first step. Infeasible storage is penalized during learning
and is a hard failure at independent forecast and inversion time.
"""

import argparse
import json
from functools import partial
from typing import NamedTuple

import numpy as np

from . import daily_fit as fit
from . import daily_joint as joint
from . import flux_fit
from . import shared_data as data
from . import shared_fit as trainer
from .delivery_capture import verify
from .fit_water import scripts

SOURCES = flux_fit.SOURCES + ("daily_evap", "ledger_decoder", "ledger_model", "ledger_fit")
TERMS = ("column", "runoff", "drainage", "deficit")
STATS = ("soil_min", "soil_max", "negative_water_days", "max_water_residual", "total_runoff", "total_drainage")


class Target(NamedTuple):
    soil: object
    runoff: object
    drainage: object


def labels(case, z):
    dz = np.asarray(case.site.water.dz)
    weight = 0.5 * (dz + np.r_[dz[1:], 0.0])
    verify(dz.shape == (11,) and abs(dz.sum() - 2000.0) < 1e-5, "mineral grid")
    return Target(z["moisture"] @ weight, z["ledger.runoff"], z["ledger.drainage"])


def read(ds, code, arm):
    verify(arm in fit.FIT_ARMS, "column training arm")
    c = ds.case(code)
    params, z = data.reference(ds.folder, ds.rows[code], c, arm)
    sample = fit.sample(c.site, c.state, c.days, z)
    targets = joint.Target(z["obs"], sample.target, sample.moisture, sample.roots)
    water = flux_fit.WaterTarget(z["temp_sol"], z["transpir"], z["wet"], z["bare"], z["store"])
    return c.site, c.state, params, c.days, targets, water, labels(c, z)


def initialize_release(samples):
    """Constrained weighted least squares, accumulated without retaining labels."""
    import scipy
    from scipy.optimize import minimize

    from .ledger_decoder import KNOTS

    gram = np.zeros((KNOTS, KNOTS))
    rhs = np.zeros(KNOTS)
    r = d = 0.0
    count = 0
    for water, cap in samples:
        q = water.runoff + water.drainage
        verify(
            np.isfinite(q).all()
            and np.isfinite(water.soil).all()
            and np.isfinite(cap)
            and cap > 0
            and np.all(water.runoff >= 0)
            and np.all(water.drainage >= 0)
            and np.all((water.soil >= 0) & (water.soil <= cap + 1e-8)),
            "training water data",
        )
        v = water.soil + q
        basis = np.maximum(v[:, None] - np.linspace(0.0, cap, KNOTS)[None, :], 0.0)
        gram += basis.T @ (basis / (1.0 + q[:, None]))
        rhs += basis.T @ (q / (1.0 + q))
        r += water.runoff.sum()
        d += water.drainage.sum()
        count += len(q)
    verify(count > 0 and r > 0 and d > 0, "missing training release")
    gram /= count
    rhs /= count
    res = minimize(
        lambda x: (0.5 * x @ gram @ x - rhs @ x, gram @ x - rhs),
        np.full(KNOTS, 1.0 / KNOTS),
        method="SLSQP",
        jac=True,
        bounds=[(0.0, 1.0)] * KNOTS,
        constraints=[dict(type="eq", fun=lambda x: x.sum() - 1.0, jac=lambda x: np.ones_like(x))],
        options=dict(maxiter=500, ftol=1e-10),
    )
    verify(
        res.success and np.min(res.x) >= -1.0e-10 and abs(res.x.sum() - 1.0) < 1.0e-8,
        ("initial water fit", res.message),
    )
    # Positive pseudocount on the initial probability vector only, never on
    # a modeled water quantity. All mixture weights are subsequently learned.
    prob = np.maximum(res.x, 0.0) + 1.0e-7
    prob /= prob.sum()
    logits = np.r_[np.log(prob), np.log(r / d)]
    return dict(scipy=scipy.__version__, days=count, iterations=int(res.nit), logits=logits.tolist())


def initialize(ds, folder, step, config):
    from . import ledger_decoder as decoder
    from .flux_boundary import load_fit

    p, norm, start = load_fit(folder, step)
    raw = json.loads((folder / "run.json").read_bytes())
    verify(
        start == flux_fit.assess.provenance(folder, step, ds.roster)
        and raw["source"] == scripts(flux_fit.SOURCES)
        and raw["kind"] == "flux_joint"
        and raw["network"] == config
        and raw["days"] == ds.count
        and raw["experiment"]["feedback"],
        "starting flux predictor",
    )

    def samples():
        for code in ds.rows:
            c = ds.case(code)
            cap = float(decoder.capacity(c.site))
            for arm in fit.FIT_ARMS:
                _, z = data.reference(ds.folder, ds.rows[code], c, arm)
                yield labels(c, z), cap

    init = initialize_release(samples())
    verify(init["days"] == ds.count * len(ds.rows) * len(fit.FIT_ARMS), "calibration population")
    return decoder.extend(p, config["seed"], init["logits"]), norm, start, init


def column_terms(d, target):
    import jax
    import jax.numpy as jnp
    import optax

    def robust(v):
        return optax.huber_loss(v).mean()

    return jnp.stack(
        (
            robust((d.soil_mm - target.soil) / 50.0),
            robust((jnp.arcsinh(d.runoff) - jnp.arcsinh(target.runoff)) / 0.1),
            robust((jnp.arcsinh(d.drainage) - jnp.arcsinh(target.drainage)) / 0.5),
            robust(jax.nn.relu(-d.soil_mm) / 10.0),
        )
    )


def objective(p, norm, site, state, params, days, target, water, column, *, feedback, emphasis, weight):
    import jax.numpy as jnp

    from . import ledger_model as model

    if not feedback:
        p = {k: jnp.zeros_like(v) if k.startswith("column_") else v for k, v in p.items()}
    d, y, f = model.loss_trace(site, state, params, days, p, norm)
    main = joint.carbon_terms(d.obs, target.obs)
    aux = fit.loss_terms(y.prediction, target.end, norm, target.moisture, target.roots)
    hydro = flux_fit.losses(y, f, water)
    balance = column_terms(d, column)
    zero, ref = d.obs[:, 0] == 0.0, target.obs[:, 0] == 0.0
    stats = jnp.stack(
        (
            d.obs[:, 0].sum(),
            d.obs[:, 1].sum(),
            d.obs[-1, 2],
            d.obs[-1, 3],
            zero.sum(),
            (zero & ~ref).sum(),
            (~zero & ref).sum(),
            jnp.max(jnp.abs(d.carbon.balance)),
            d.transpir.sum(),
            d.wet.sum(),
            d.bare.sum(),
            d.ground.sum(),
            d.canopy_balance.max(),
            d.soil_mm.min(),
            d.soil_mm.max(),
            (d.soil_mm < 0).sum(),
            jnp.max(jnp.abs(d.water_residual)),
            d.runoff.sum(),
            d.drainage.sum(),
        )
    )
    value = main.mean() + emphasis * aux.mean() + hydro.mean() + weight * balance.mean()
    return value, (jnp.concatenate((main, aux, hydro, balance)), stats)


def run(args):
    proc, record, ds, begin = trainer.setup(args)
    verify(args.fit is not None and np.isfinite(args.weight) and args.weight > 0.0, "column settings")
    from . import ledger_decoder as decoder

    p, norm, start, init = initialize(ds, args.fit, args.step, record["network"])
    record.update(
        source=scripts(SOURCES),
        starting=start,
        kind="column_joint",
        arms=list(fit.FIT_ARMS),
        experiment=dict(feedback=bool(args.feedback), weight=args.weight, release=init),
        components=joint.TERMS + flux_fit.WATER_TERMS + TERMS,
        summary=joint.SUMMARY + flux_fit.WATER_STATS + STATS,
    )
    tasks = list(trainer.steps(ds, args.epochs, args.seed, args.batch))
    fn = partial(objective, feedback=bool(args.feedback), emphasis=args.emphasis, weight=args.weight)
    trainer.train(
        args,
        proc,
        record,
        ds,
        (p, norm),
        partial(read, ds),
        fn,
        tasks,
        begin,
        sources=SOURCES,
        restore=decoder.restore,
        load_fit=decoder.load_fit,
    )


if __name__ == "__main__":
    parser = trainer.inputs(argparse.ArgumentParser(description=__doc__))
    parser.add_argument("--feedback", choices=(0, 1), type=int, required=True)
    parser.add_argument("--weight", type=float, default=1.0)
    run(parser.parse_args())
