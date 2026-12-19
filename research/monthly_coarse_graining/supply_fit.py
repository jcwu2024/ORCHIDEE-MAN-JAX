"""Isolate supervision for interruptions of daylight water supply.

This changes only the training loss of the direct daily model. It never
replaces the physical activity gate or its derivative at forecast time.
"""

import argparse
import json
from functools import partial

import numpy as np

from . import daily_fit as fit
from . import daily_joint as joint
from . import shared_fit as trainer
from .delivery_capture import verify
from .fit_water import scripts

SOURCES = trainer.SOURCES + ("shared_assess", "shared_score", "supply_fit")
NAMES = ("daylight_supply", "any_daylight_supply", "dry_day_overlap")
STATS = ("unserved_days", "missed_unserved", "false_unserved")


def inlet(logit, target_end, initial_h):
    """Shift end-of-interval scores through midnight and across year boundaries."""
    import jax.numpy as jnp

    if logit.shape != target_end.shape or logit.ndim != 2 or logit.shape[1] != 48:
        raise ValueError("expected matching sequences of 48 interval ends")

    def shift(x, first):
        return jnp.concatenate((jnp.atleast_1d(first), x.ravel()[:-1])).reshape(x.shape)

    # The first state is known and fixed. It needs no fitted score.
    wet0 = initial_h > 1e-8
    return shift(logit, jnp.where(wet0, 50.0, -50.0)), shift(target_end > 1e-8, wet0)


def interruption(logit, target_end, swdown, initial_h):
    """Train illuminated-interval and whole-day occurrence, without using GPP as a water label.

    At a given lighted time the source requires humrel > 1e-8, among
    other conditions (diffuco.f90 diffuco_trans_co2 2338-2384).
    Positive logits denote the decoder's open gate. A positive maximum
    denotes at least one open gate in daylight. Scores are auxiliary
    quantities only. We do not smooth the forward photosynthesis gate.
    """
    import jax
    import jax.numpy as jnp
    import optax

    if swdown.shape != logit.shape:
        raise ValueError("daylight shape")
    scores, wet = inlet(logit, target_end, initial_h)
    light = swdown > 1e-8
    lit_day = jnp.any(light, axis=1)
    by_day = jnp.max(jnp.where(light, scores, -jnp.inf), axis=1)
    by_day = jnp.where(lit_day, by_day, 0.0)
    some = jnp.any(light & wet, axis=1)

    def loss(x, truth, use):
        # Equal cost per observation within class, tempered inverse
        # frequency across classes, never divide by an absent class.
        count = jnp.where(truth, jnp.sum(truth & use), jnp.sum(~truth & use))
        weights = use.astype(x.dtype) / jnp.sqrt(jnp.maximum(count, 1).astype(x.dtype))
        ce = optax.sigmoid_binary_cross_entropy(x, truth.astype(x.dtype))
        return jnp.sum(weights * ce) / jnp.maximum(1.0, weights.sum())

    dry = ~some & lit_day
    pred = jax.nn.sigmoid(-by_day) * lit_day
    dice = 1.0 - (2 * jnp.sum(pred * dry) + 1.0) / (jnp.sum(pred) + dry.sum() + 1.0)
    parts = jnp.stack((loss(scores, wet, light), loss(by_day, some, lit_day), dice))
    no_supply = (by_day <= 0) & lit_day
    stats = jnp.stack((dry.sum(), (dry & ~no_supply).sum(), (no_supply & ~dry).sum()))
    return parts, stats


def add(value, parts, stats, logit, target_end, swdown, initial_h, weight):
    import jax.numpy as jnp

    extra, events = interruption(logit, target_end, swdown, initial_h)
    return value + weight * extra.mean(), (jnp.concatenate((parts, extra)), jnp.concatenate((stats, events)))


def conditional(p, norm, sample, swdown, initial_h, *, weight):
    import jax.numpy as jnp

    y = fit.predict(p, norm, sample)
    parts = fit.loss_terms(y, sample.target, norm, sample.moisture, sample.roots)
    stats = jnp.sum((y.logit > 0.0) != (sample.target.humrel > 1.0e-8))[None]
    return add(parts.mean(), parts, stats, y.logit, sample.target.humrel, swdown, initial_h, weight)


def coupled(p, norm, site, state, params, days, target, *, emphasis, weight):
    import jax.numpy as jnp

    from . import daily_reduced as model

    _, (d, y, _) = model.integrate(site, state, params, days, p, norm, trace=True, remat=True)
    main = joint.carbon_terms(d.obs, target.obs)
    aux = fit.loss_terms(y, target.end, norm, target.moisture, target.roots)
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
        )
    )
    return add(
        main.mean() + emphasis * aux.mean(),
        jnp.concatenate((main, aux)),
        stats,
        y.logit,
        target.end.humrel,
        days.air.swdown,
        state.fast.humrel,
        weight,
    )


def run(args):
    from . import shared_assess as assess

    proc, record, ds, begin = trainer.setup(args)
    verify(np.isfinite(args.weight) and args.weight >= 0, "interruption weight")
    record.update(source=scripts(SOURCES), arms=list(fit.FIT_ARMS), experiment=dict(weight=args.weight))
    if args.fit is None:
        p, norm, start = trainer.start_weights(args, ds, record["network"])
        record.update(
            kind="supply_conditional",
            starting=start,
            components=fit.COMPONENTS + NAMES,
            summary=("supply_gate_misses",) + STATS,
        )
        objective = partial(conditional, weight=args.weight)

        def get(site, arm):
            c = ds.case(site)
            return ds.read(site, arm)[1], c.days.air.swdown, c.state.fast.humrel
    else:
        prev = json.loads((args.fit / "run.json").read_bytes())
        p, norm, start = fit.load_fit(args.fit, args.step)
        verify(
            start == assess.provenance(args.fit, args.step, ds.roster)
            and prev["network"] == record["network"]
            and prev["days"] == record["days"]
            and prev["kind"] == "supply_conditional"
            and prev["experiment"] == record["experiment"]
            and prev["source"] == record["source"],
            "interruption pretraining provenance",
        )
        record.update(
            kind="supply_joint", starting=start, components=joint.TERMS + NAMES, summary=joint.SUMMARY + STATS
        )
        get = ds.coupled
        objective = partial(coupled, weight=args.weight, emphasis=args.emphasis)
    tasks = list(trainer.steps(ds, args.epochs, args.seed, args.batch))
    trainer.train(args, proc, record, ds, (p, norm), get, objective, tasks, begin, sources=SOURCES)


if __name__ == "__main__":
    parser = trainer.inputs(argparse.ArgumentParser(description=__doc__))
    parser.add_argument("--weight", type=float, required=True)
    run(parser.parse_args())
