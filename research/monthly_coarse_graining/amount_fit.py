"""Supervise illuminated, physically supplied amplitudes at three time scales.

This is a paired training-loss comparison on the unchanged direct daily
model. Predictions never consume any of the masks or values below.
"""

import argparse
import json
from functools import partial

import numpy as np

from . import daily_fit as fit
from . import daily_joint as joint
from . import shared_assess as assess
from . import shared_fit as trainer
from .delivery_capture import verify
from .fit_water import scripts

SOURCES = trainer.SOURCES + ("shared_score", "shared_assess", "amount_fit")
TERMS = ("lit_wet_amount", "lit_wet_day", "lit_wet_month")


def illuminated(amount, truth_end, swdown):
    """MSE on positive target entries; count each nonempty day/month once.

    Pair each interval's prediction with the *following* source interval's
    shortwave. The fixed initial h and the unused terminal emission are not
    fitted. The same shift applies across midnight and across years.
    """
    import jax
    import jax.numpy as jnp

    if (
        amount.shape != truth_end.shape
        or amount.shape != swdown.shape
        or amount.ndim != 2
        or amount.shape[1] != 48
        or not len(amount)
        or len(amount) % 365
    ):
        raise ValueError("expected full noleap years of aligned half-hour values")

    def entry(x):
        return jnp.concatenate((jnp.zeros(1, dtype=x.dtype), x.reshape(-1)[:-1])).reshape(x.shape)

    target = entry(truth_end)
    use = (target > 1.0e-8) & (swdown > 1.0e-8)
    errors = jnp.where(use, entry(amount) - target, 0.0)
    num, den = errors.sum(axis=1), use.sum(axis=1)

    def by_month(v):
        return jax.ops.segment_sum(v, jnp.asarray(joint.MONTH), num_segments=12, indices_are_sorted=True)

    def monthly(a):
        return jax.vmap(by_month)(a.reshape((-1, 365)))

    def square(mean, count):
        return 0.5 * jnp.sum(mean**2) / jnp.maximum(1, count)

    def within(total, count):
        return square(total / jnp.maximum(1, count), jnp.sum(count > 0))

    return jnp.stack(
        (square(errors, use.sum()) / 0.20**2, within(num, den) / 0.15**2, within(monthly(num), monthly(den)) / 0.10**2)
    )


def objective(p, norm, site, state, params, days, target, *, weight, emphasis):
    import jax.numpy as jnp

    from . import daily_reduced as model

    _, (d, y, _) = model.integrate(site, state, params, days, p, norm, trace=True, remat=True)
    main = joint.carbon_terms(d.obs, target.obs)
    aux = fit.loss_terms(y, target.end, norm, target.moisture, target.roots)
    amount = illuminated(y.amount, target.end.humrel, days.air.swdown)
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
        )
    )
    value = main.mean() + emphasis * aux.mean() + weight * amount.mean()
    return value, (jnp.concatenate((main, aux, amount)), stats)


def starting(folder, step, ds, network):
    p, norm, start = fit.load_fit(folder, step)
    meta = json.loads((folder / "run.json").read_bytes())
    expected = scripts(trainer.SOURCES)
    if (
        ds.roster["prefix"] == 8
        and start["weights"] == "79c7d37b872c46a1507841381c0d326c965135e9e4427c6ae97926dbf7828f5d"
    ):
        expected["shared_fit"] = "ec3164b5a84dc8143e24d25e903c50105203e81992049101018cb8c980d0cf88"
    verify(
        start == assess.provenance(folder, step, ds.roster)
        and meta["source"] == expected
        and meta["days"] == ds.count
        and meta["kind"] == "joint"
        and meta["network"] == network,
        "joint training provenance",
    )
    return p, norm, start


def run(args):
    proc, record, ds, begin = trainer.setup(args)
    verify(args.fit and np.isfinite(args.weight) and args.weight >= 0, "amount options")
    p, norm, start = starting(args.fit, args.step, ds, record["network"])
    record.update(
        source=scripts(SOURCES),
        arms=list(fit.FIT_ARMS),
        starting=start,
        kind="amount_joint",
        experiment=dict(weight=args.weight),
        components=joint.TERMS + TERMS,
        summary=joint.SUMMARY,
    )
    schedule = list(trainer.steps(ds, args.epochs, args.seed, args.batch))
    fn = partial(objective, weight=args.weight, emphasis=args.emphasis)
    trainer.train(args, proc, record, ds, (p, norm), ds.coupled, fn, schedule, begin, sources=SOURCES)


if __name__ == "__main__":
    parser = trainer.inputs(argparse.ArgumentParser(description=__doc__))
    parser.add_argument("--weight", type=float, required=True)
    run(parser.parse_args())
