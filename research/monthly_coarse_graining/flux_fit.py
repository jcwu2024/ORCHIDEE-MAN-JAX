"""Learn a daily surface boundary with a controlled, signed canopy-flux feedback path."""

import argparse
import json
from functools import partial
from typing import NamedTuple

import numpy as np

from . import daily_fit as fit
from . import daily_joint as joint
from . import shared_assess as assess
from . import shared_data as data
from . import shared_fit as trainer
from .delivery_capture import verify
from .fit_water import scripts

SOURCES = trainer.SOURCES + (
    "shared_score",
    "shared_assess",
    "canopy_bridge",
    "flux_day",
    "negative_gpp",
    "flux_boundary",
    "flux_model",
    "flux_fit",
)
WATER_TERMS = ("surface_temperature", "transpir", "wet", "bare", "daily_water", "store")
WATER_STATS = ("total_transpir", "total_wet", "total_bare", "total_ground", "max_interception_residual")


class WaterTarget(NamedTuple):
    temperature: object
    transpir: object
    wet: object
    bare: object
    store: object


def read(ds, site, arm):
    verify(arm in fit.FIT_ARMS, "unexpected water training arm")
    case = ds.case(site)
    params, z = data.reference(ds.folder, ds.rows[site], case, arm)
    sample = fit.sample(case.site, case.state, case.days, z)
    carbon = joint.Target(z["obs"], sample.target, sample.moisture, sample.roots)
    water = WaterTarget(z["temp_sol"], z["transpir"], z["wet"], z["bare"], z["store"])
    return case.site, case.state, params, case.days, carbon, water


def losses(y, flux, ref):
    import jax.numpy as jnp
    import optax

    def mean(x):
        return jnp.mean(optax.huber_loss(x))

    errors = jnp.stack([getattr(flux, k) - getattr(ref, k) for k in ("transpir", "wet", "bare")], axis=-1)
    return jnp.stack(
        (
            mean((y.temperature - ref.temperature) / 2.0),
            mean(errors[..., 0] / 0.05),
            mean(errors[..., 1] / 0.05),
            mean(errors[..., 2] / 0.05),
            mean(errors.sum(axis=1) / 0.5),
            mean((flux.store[:, -1] - ref.store) / 0.10),
        )
    )


def objective(p, norm, site, state, params, days, target, water, *, emphasis=1.0, weight=1.0, feedback=True):
    import jax.numpy as jnp

    from . import flux_model as model

    if not feedback:
        p = dict(p, water_context=jnp.zeros_like(p["water_context"]))
    _, (d, y, f) = model.integrate(site, state, params, days, p, norm, trace=True, remat=True)
    main = joint.carbon_terms(d.obs, target.obs)
    aux = fit.loss_terms(y.prediction, target.end, norm, target.moisture, target.roots)
    hydrology = losses(y, f, water)
    z, ref = d.obs[:, 0] == 0.0, target.obs[:, 0] == 0.0
    stats = jnp.stack(
        (
            d.obs[:, 0].sum(),
            d.obs[:, 1].sum(),
            d.obs[-1, 2],
            d.obs[-1, 3],
            z.sum(),
            (z & ~ref).sum(),
            (~z & ref).sum(),
            jnp.max(jnp.abs(d.carbon.balance)),
            d.transpir.sum(),
            d.wet.sum(),
            d.bare.sum(),
            d.ground.sum(),
            jnp.max(d.canopy_balance),
        )
    )
    loss = main.mean() + emphasis * aux.mean() + weight * hydrology.mean()
    return loss, (jnp.concatenate((main, aux, hydrology)), stats)


def initialize(folder, step, roster, days, network):
    from . import flux_boundary as decoder

    initial = json.loads((folder / "run.json").read_bytes())
    p, norm, start = fit.load_fit(folder, step)
    expected = scripts(trainer.SOURCES)
    # The original seven-site pilot predates the callback hooks in shared_fit
    # (2582ccd9). All scientific source digests must still match exactly.
    if roster["prefix"] == 8 and start["weights"] == "79c7d37b872c46a1507841381c0d326c965135e9e4427c6ae97926dbf7828f5d":
        expected["shared_fit"] = "ec3164b5a84dc8143e24d25e903c50105203e81992049101018cb8c980d0cf88"
    verify(
        start == assess.provenance(folder, step, roster)
        and initial["source"] == expected
        and initial["network"] == network
        and initial["days"] == days
        and initial["kind"] == "joint",
        "flux initial weights",
    )
    return decoder.extend(p, network["seed"]), norm, start


def run(args):
    proc, record, ds, begin = trainer.setup(args)
    from . import flux_boundary as decoder

    verify(args.fit is not None and np.isfinite(args.weight) and args.weight >= 0, "flux settings")
    p, norm, start = initialize(args.fit, args.step, ds.roster, record["days"], record["network"])
    experiment = dict(feedback=bool(args.feedback), weight=args.weight)
    record.update(
        source=scripts(SOURCES),
        arms=list(fit.FIT_ARMS),
        experiment=experiment,
        starting=start,
        kind="flux_joint",
        components=joint.TERMS + WATER_TERMS,
        summary=joint.SUMMARY + WATER_STATS,
    )
    tasks = list(trainer.steps(ds, args.epochs, args.seed, args.batch))
    trainer.train(
        args,
        proc,
        record,
        ds,
        (p, norm),
        partial(read, ds),
        partial(objective, emphasis=args.emphasis, **experiment),
        tasks,
        begin,
        sources=SOURCES,
        restore=decoder.restore,
        load_fit=decoder.load_fit,
    )


if __name__ == "__main__":
    parser = trainer.inputs(argparse.ArgumentParser(description=__doc__))
    parser.add_argument("--feedback", type=int, choices=(0, 1), required=True)
    parser.add_argument("--weight", type=float, default=1.0)
    run(parser.parse_args())
