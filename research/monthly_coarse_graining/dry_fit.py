"""Optimize the half-hour soil ledger with or without the under-residual restriction."""

import argparse
import json
from functools import partial

import numpy as np

from . import daily_fit as fit
from . import daily_joint as joint
from . import flux_fit, ledger_fit
from . import shared_fit as trainer
from .delivery_capture import sha, verify
from .fit_water import scripts

SOURCES = ledger_fit.SOURCES + ("dry_exchange", "scalar_under", "dry_model", "dry_fit")
STATS = ledger_fit.STATS + ("min_step_mm", "negative_steps", "dry_steps", "blocked_steps", "step_balance")


def restore(path, digest, config):
    from . import daily_boundary as net
    from . import dry_model, flux_boundary, ledger_decoder

    seed = config["seed"]
    p = flux_boundary.extend(net.initialize(**config), seed)
    p = dry_model.extend(ledger_decoder.extend(p, seed, np.zeros(ledger_decoder.KNOTS + 1)))

    def scale(n):
        return net.Scale(np.zeros(n), np.ones(n))

    p, norm = trainer.load_tree(path, digest, (p, net.Norm(scale(13), scale(()), scale(11))))
    verify(all(np.all(s.divisor > 0.0) for s in norm), "normalizer")
    return p, norm


def load_fit(folder, which=None):
    raw = (folder / "run.json").read_bytes()
    r = json.loads(raw)
    verify(
        r["kind"] == "dry_limit"
        and r["source"] == scripts(SOURCES)
        and type(r["experiment"]["restrict"]) is bool
        and all(r[k] == r["contract"][k] for k in ("kind", "source", "network", "experiment", "roster", "physics")),
        "dry model provenance",
    )
    step = r["completed"] if which is None else which
    verify(0 <= step <= r["completed"], "dry model step")
    ck = r["checkpoints"][str(step)]
    verify(ck["file"] == f"weights-{step:05d}.npz", "checkpoint filename")
    p, norm = restore(folder / ck["file"], ck["sha"], r["network"])
    return p, norm, dict(report=sha(raw), step=step, weights=ck["sha"], network=r["network"])


def initialize(ds, folder, config):
    from . import dry_model, ledger_decoder

    p, norm, start = ledger_decoder.load_fit(folder)
    raw = json.loads((folder / "run.json").read_bytes())
    verify(
        start == flux_fit.assess.provenance(folder, None, ds.roster)
        and raw["days"] == ds.count
        and raw["network"] == config
        and raw["experiment"]["feedback"],
        "starting column predictor",
    )
    return dry_model.extend(p), norm, start


def objective(p, norm, site, state, params, days, target, water, column, *, restrict, emphasis, weight):
    import jax
    import jax.numpy as jnp
    import optax

    from . import dry_model as model

    d, y, f = model.loss_trace(site, state, params, days, p, norm, restrict=restrict)
    main = joint.carbon_terms(d.obs, target.obs)
    aux = fit.loss_terms(y.prediction, target.end, norm, target.moisture, target.roots)
    hydro = flux_fit.losses(y, f, water)
    balance = ledger_fit.column_terms(d, column)
    balance = balance.at[-1].set(optax.huber_loss(jax.nn.relu(-d.min_step_mm) / 10.0).mean())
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
            (d.soil_mm < 0.0).sum(),
            jnp.max(jnp.abs(d.water_residual)),
            d.runoff.sum(),
            d.drainage.sum(),
            d.min_step_mm.min(),
            d.negative_steps.sum(),
            d.dry_steps.sum(),
            d.blocked_steps.sum(),
            d.step_balance.max(),
        )
    )
    loss = main.mean() + emphasis * aux.mean() + hydro.mean() + weight * balance.mean()
    return loss, (jnp.concatenate((main, aux, hydro, balance)), stats)


def run(args):
    proc, r, ds, begin = trainer.setup(args)
    verify(args.step is None and args.fit is not None and np.isfinite(args.weight) and args.weight > 0.0, "settings")
    p, norm, start = initialize(ds, args.fit, r["network"])
    r.update(
        source=scripts(SOURCES),
        kind="dry_limit",
        starting=start,
        arms=list(fit.FIT_ARMS),
        experiment=dict(restrict=bool(args.restrict), weight=args.weight),
        components=joint.TERMS + flux_fit.WATER_TERMS + ledger_fit.TERMS,
        summary=joint.SUMMARY + flux_fit.WATER_STATS + STATS,
    )
    tasks = list(trainer.steps(ds, args.epochs, args.seed, args.batch))
    fn = partial(objective, restrict=bool(args.restrict), emphasis=args.emphasis, weight=args.weight)
    trainer.train(
        args,
        proc,
        r,
        ds,
        (p, norm),
        partial(ledger_fit.read, ds),
        fn,
        tasks,
        begin,
        sources=SOURCES,
        restore=restore,
        load_fit=load_fit,
    )


if __name__ == "__main__":
    parser = trainer.inputs(argparse.ArgumentParser(description=__doc__))
    parser.add_argument("--restrict", type=int, choices=(0, 1), required=True)
    parser.add_argument("--weight", type=float, default=1.0)
    run(parser.parse_args())
