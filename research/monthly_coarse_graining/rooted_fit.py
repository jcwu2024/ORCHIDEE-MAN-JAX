"""Train the root-support decoder against the same fixed trajectories as the direct decoder."""

import argparse
from functools import partial

import numpy as np

from . import daily_joint as joint
from . import shared_fit as trainer
from .delivery_capture import verify
from .fit_water import scripts

SOURCES = trainer.SOURCES + ("root_replay", "rooted_boundary", "rooted_model", "rooted_fit")


def conditional(p, norm, s, reset_roots, initial_h, year):
    import jax.numpy as jnp

    from . import rooted_boundary as b

    y = b.prescribed(p, norm, s, reset_roots, initial_h, year)
    terms = b.losses(y, s.target, norm, s.moisture, s.roots)
    miss = jnp.sum((y.end.humrel > 1e-8) != (s.target.humrel > 1e-8))
    support = jnp.sum((y.roots > 0) != (s.roots > 0))
    return terms.mean(), (terms, jnp.stack((miss, support)))


def coupled(p, norm, site, state, params, days, target, *, emphasis):
    import jax.numpy as jnp

    from . import rooted_boundary as b
    from . import rooted_model as model

    _, (d, y, _) = model.integrate(site, state, params, days, p, norm, trace=True, remat=True)
    main = joint.carbon_terms(d.obs, target.obs)
    aux = b.losses(y, target.end, norm, target.moisture, target.roots)
    miss, z = target.obs[:, 0] == 0.0, d.obs[:, 0] == 0.0
    stats = jnp.stack(
        (
            d.obs[:, 0].sum(),
            d.obs[:, 1].sum(),
            d.obs[-1, 2],
            d.obs[-1, 3],
            z.sum(),
            (z & ~miss).sum(),
            (~z & miss).sum(),
            jnp.max(jnp.abs(d.carbon.balance)),
        )
    )
    return main.mean() + emphasis * aux.mean(), (jnp.concatenate((main, aux)), stats)


def run(args):
    proc, record, ds, begin = trainer.setup(args)
    import jax

    from . import rooted_boundary as b

    record.update(source=scripts(SOURCES), arms=list(trainer.fit.FIT_ARMS))
    # Validate domain before conditional training too. Production scan also checks USDA2.
    for site in ds.rows:
        c = ds.case(site)
        verify(
            np.all(c.site.heat.njsc == 2)
            and c.site.initial_roots.shape == (11,)
            and c.site.initial_roots[0] == 0
            and np.all(c.site.initial_roots >= 0)
            and abs(c.site.initial_roots.sum() - 1.0) < 1e-10,
            "expected USDA2 root configuration",
        )
    if args.fit is None:
        verify(args.step is None, "step without initialization")
        p, norm = b.initialize(**record["network"]), jax.device_put(ds.normalizer())
        record.update(
            kind="rooted_conditional",
            starting=None,
            components=b.TERMS,
            summary=["supply_gate_misses", "support_misses"],
        )
        objective = conditional

        def get(site, arm):
            c = ds.case(site)
            return ds.read(site, arm)[1], c.site.initial_roots, c.state.fast.humrel, c.days.new_year
    else:
        import json

        from .shared_assess import provenance

        p, norm, start = b.load_fit(args.fit, args.step)
        prev = json.loads((args.fit / "run.json").read_bytes())
        verify(
            start == provenance(args.fit, args.step, ds.roster)
            and prev["kind"] == "rooted_conditional"
            and prev["network"] == record["network"]
            and prev["days"] == record["days"]
            and prev["source"] == record["source"],
            "pretraining provenance",
        )
        record.update(kind="rooted_joint", starting=start, components=joint.TERMS[:5] + b.TERMS, summary=joint.SUMMARY)
        get = ds.coupled
        objective = partial(coupled, emphasis=args.emphasis)
    tasks = list(trainer.steps(ds, args.epochs, args.seed, args.batch))
    trainer.train(
        args,
        proc,
        record,
        ds,
        (p, norm),
        get,
        objective,
        tasks,
        begin,
        sources=SOURCES,
        restore=b.restore,
        load_fit=b.load_fit,
    )


if __name__ == "__main__":
    run(trainer.inputs(argparse.ArgumentParser(description=__doc__)).parse_args())
