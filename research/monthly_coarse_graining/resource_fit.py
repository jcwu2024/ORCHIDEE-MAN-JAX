"""Matched 24-year supervision of the original allocation resource or its soil input.

Only the training objective changes. Forward calls use the unmodified daily
decoder and physical stock transition with no labels in the recurrent state.
"""

import argparse
from functools import partial
from pathlib import Path

import numpy as np

from . import canopy_levels, long_fit, long_labels, long_panel
from . import daily_fit as fit
from . import daily_joint as joint
from . import shared_data as data
from . import shared_fit as trainer
from .delivery_capture import verify
from .fit_water import scripts

SOURCES = canopy_levels.SOURCES + ("resource_fit",)
AUXILIARY = ("resource", "moisture")
STATS = ("resource_bias", "resource_mae", "soil_input_bias", "soil_input_mae", "soil_input_predicted")
RESOURCE_SCALE = 0.05
KL_WEIGHT = 20.0
EPS = 1.0e-12


def terms(actual, reference, predicted_soil, target_soil, weights):
    """Match daily resource or the unclipped moisture input before 20-day relaxation.

    Predictions and labels contain 48 post-HYDROL values per day directly.
    Avoid the one-step lag reserved for surface humidity and water stress.
    """
    import jax.numpy as jnp
    import optax

    if (
        actual.ndim != 1
        or actual.shape != reference.shape
        or predicted_soil.shape != target_soil.shape
        or predicted_soil.shape != (len(actual), 48, 11)
        or weights.shape != (11,)
    ):
        raise ValueError("daily resource and 48 by 11 soil fields")

    def effective(x):
        return jnp.sum(jnp.mean(x, axis=1) * weights, axis=-1)

    p = effective(predicted_soil)
    t = effective(target_soil)
    a = jnp.clip(p, EPS, 1 - EPS)
    b = jnp.clip(t, EPS, 1 - EPS)
    kl = b * (jnp.log(b) - jnp.log(a)) + (1 - b) * (jnp.log1p(-b) - jnp.log1p(-a))
    diff = actual - reference
    values = jnp.stack((optax.huber_loss(diff / RESOURCE_SCALE).mean(), KL_WEIGHT * kl.mean()))
    stats = jnp.stack((diff.mean(), jnp.abs(diff).mean(), (p - t).mean(), jnp.abs(p - t).mean(), p.mean()))
    return values, stats


def trajectory(p, norm, site, column, params, days, block=long_fit.BLOCK):
    """Identical checkpoint boundaries to span24 with one extra daily scalar."""
    import jax

    from . import daily_reduced as model

    n = len(days.end_clock)
    if not n or block < 1 or n % block:
        raise ValueError("incomplete time block")
    chunks = jax.tree.map(lambda a: a.reshape((n // block, block, *a.shape[1:])), days)

    def advance(state, part):
        enc = model.encode(p, norm, part)
        end, (daily, pred, _) = model.scan(site, state, params, enc, p, norm, trace=True, remat=True)
        return end, (daily.obs, daily.carbon.balance, pred, daily.carbon.resource)

    end, records = jax.lax.scan(jax.checkpoint(advance), model.begin(p, column), chunks)
    return end, jax.tree.map(lambda a: a.reshape((n, *a.shape[2:])), records)


def objective(p, norm, site, state, params, days, target, reference, *, auxiliary, emphasis):
    import jax.numpy as jnp

    _, (obs, balance, pred, resource) = trajectory(p, norm, site, state, params, days)
    main = joint.carbon_terms(obs, target.obs)
    aux = fit.loss_terms(pred, target.end, norm, target.moisture, target.roots)
    extra, diagnostics = terms(
        resource, reference, pred.end.shumdiag, target.end.shumdiag, site.geometry.nitrogen_weights
    )
    null = obs[:, 0] == 0.0
    ref = target.obs[:, 0] == 0.0
    stats = jnp.stack(
        (
            obs[:, 0].sum(),
            obs[:, 1].sum(),
            obs[-1, 2],
            obs[-1, 3],
            null.sum(),
            (null & ~ref).sum(),
            (~null & ref).sum(),
            jnp.max(jnp.abs(balance)),
        )
    )
    loss = main.mean() + emphasis * aux.mean()
    if auxiliary != "control":
        loss = loss + extra[AUXILIARY.index(auxiliary)]
    return loss, (jnp.concatenate((main, aux, extra)), jnp.concatenate((stats, diagnostics)))


class Dataset(long_fit.Dataset):
    def get(self, code, arm):
        verify(code in self.rows and arm in fit.FIT_ARMS, "outside long training roster")
        row = self.rows[code]
        if code not in self.cases:
            self.cases[code] = long_fit.case_input(self.args.physical, row, self.ident, long_labels.DAYS)
        case = self.cases[code]
        params, z = data.reference(self.args.labels, row, case, arm)
        sample = fit.sample(case.site, case.state, case.days, z)
        target = joint.Target(z["obs"], sample.target, sample.moisture, sample.roots)
        values = z["carbon.resource"]
        weights = np.asarray(case.site.geometry.nitrogen_weights)
        verify(
            weights.shape == (11,) and np.all(weights >= 0) and abs(weights.sum() - 1.0) < 1.0e-12,
            "nitrogen depth weights",
        )
        verify(
            values.shape == (long_labels.DAYS,)
            and values.min() >= 0.1
            and values.max() <= 1.0
            and z["shumdiag"].min() >= 0
            and z["shumdiag"].max() <= 1,
            "bounded physical targets",
        )
        return case.site, case.state, params, case.days, target, values


def run(args):
    verify(
        args.fit is not None
        and args.step is None
        and args.prefix is None
        and args.years == 6
        and args.seed == 17
        and args.batch == 1
        and args.epochs == 8
        and args.rate == 0.0001
        and args.emphasis == 1.0,
        "matched span24 schedule",
    )
    verify((args.auxiliary == "control") == bool(args.control), "neutral control reference")
    proc, r, original, begin = trainer.setup(args)
    verify(r["physics"] == long_panel.PHYSICS, "physical source")
    p, norm, receipt = long_fit.start(args.fit, original.roster, r["network"])
    ds = Dataset(args, r["runtime"], original.roster)
    r.update(
        kind="allocation_resource_supervision",
        source=scripts(SOURCES),
        starting=receipt,
        days=long_labels.DAYS,
        arms=list(fit.FIT_ARMS),
        components=joint.TERMS + AUXILIARY,
        summary=joint.SUMMARY + STATS,
        experiment=dict(
            auxiliary=args.auxiliary,
            kl_weight=KL_WEIGHT,
            resource_scale=RESOURCE_SCALE,
            block=long_fit.BLOCK,
            training=ds.admission,
        ),
    )
    fn = partial(objective, auxiliary=args.auxiliary, emphasis=args.emphasis)
    if args.control:
        verify(
            len(AUXILIARY) == len(canopy_levels.AUXILIARY) and len(STATS) == len(canopy_levels.STATS), "control slices"
        )
        return canopy_levels.check(args, proc, r, ds, p, norm, fn, begin)
    tasks = list(trainer.steps(ds, args.epochs, args.seed, args.batch))
    trainer.train(args, proc, r, ds, (p, norm), ds.get, fn, tasks, begin, sources=SOURCES, recheck=ds.recheck)


if __name__ == "__main__":
    parser = trainer.inputs(argparse.ArgumentParser(description=__doc__))
    parser.add_argument("--auxiliary", choices=(*AUXILIARY, "control"), required=True)
    parser.add_argument("--control", type=Path)
    for name in ("physical", "labels"):
        parser.add_argument("--" + name, required=True, type=Path)
    run(parser.parse_args())
