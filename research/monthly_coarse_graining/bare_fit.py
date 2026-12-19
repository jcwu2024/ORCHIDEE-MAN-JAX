"""Matched continuation of the dry-column pilot with identifiable HYDROL targets.

This adds a training loss only. Neither the predictor nor its initial values
receive recovered labels, eligibility flags or future soil water.
"""

import argparse
import json
from functools import partial
from typing import NamedTuple

import numpy as np

from . import daily_fit as fit
from . import daily_joint as joint
from . import dry_assess, dry_fit, flux_fit, ledger_fit, shared_assess
from . import shared_data as data
from . import shared_fit as trainer
from .compact_run import compile_checked, execute
from .delivery_capture import sha, verify
from .fit_water import scripts

SOURCES = dry_fit.SOURCES + ("bare_target", "bare_fit")
BETA_SCALE = 0.05


class Observed(NamedTuple):
    value: object
    valid: object


def extract(site, state, days, inputs):
    from . import bare_target

    z = bare_target.recover(site, state, days, inputs).target
    return Observed(z.limit, z.valid)


class Examples:
    """Stream full training examples and memoize only recovered scalars and masks."""

    def __init__(self, ds, record):
        self.ds = ds
        self.cache = {}
        self.record = record
        self.exe = None

    def __call__(self, code, arm):
        import jax

        from . import bare_target

        verify(arm in fit.FIT_ARMS, "training arm")
        ds = self.ds
        c = ds.case(code)
        params, z = data.reference(ds.folder, ds.rows[code], c, arm)
        key = code, arm
        if key not in self.cache:
            args = jax.device_put((c.site, c.state, c.days, bare_target.from_labels(z)))
            if self.exe is None:
                self.exe, self.record["build"] = compile_checked(extract, *args)
            row, timing = execute(self.exe, *args)
            row = jax.device_get(row)
            valid = row.valid.ravel()[1:]
            targets = row.value.ravel()[1:][valid]
            verify(len(targets) > 0 and np.all((0.0 <= targets) & (targets <= 1.0)), "identified limit")
            self.cache[key] = row
            self.record.setdefault("rows", {}).setdefault(code, {})[arm] = dict(
                size=len(valid),
                used=len(targets),
                zero=int((targets == 0).sum()),
                sha=sha(row.value.tobytes() + row.valid.tobytes()),
                **timing,
            )
        sample = fit.sample(c.site, c.state, c.days, z)
        carbon = joint.Target(z["obs"], sample.target, sample.moisture, sample.roots)
        water = flux_fit.WaterTarget(z["temp_sol"], z["transpir"], z["wet"], z["bare"], z["store"])
        return c.site, c.state, params, c.days, carbon, water, ledger_fit.labels(c, z), self.cache[key]


def limit_term(emitted, target):
    """Pair every step exit with the next entry, including day and year boundaries."""
    import jax.numpy as jnp
    import optax

    if (
        emitted.ndim != 2
        or emitted.shape[1] != 48
        or not len(emitted)
        or target.value.shape != emitted.shape
        or target.valid.shape != emitted.shape
        or target.valid.dtype != jnp.bool_
    ):
        raise ValueError("expected matching days by 48 and boolean eligibility")
    use = target.valid.ravel()[1:]
    # The first entry is the physical checkpoint. The last exit has no target.
    err = jnp.where(use, emitted.ravel()[:-1] - target.value.ravel()[1:], 0.0)
    n = jnp.maximum(use.sum(), 1)
    return optax.huber_loss(err / BETA_SCALE).sum() / n, jnp.abs(err).sum() / n


def objective(p, norm, site, state, params, days, target, water, column, identified, *, emphasis, weight, supervise):
    import jax
    import jax.numpy as jnp
    import optax

    from . import dry_model

    d, y, f = dry_model.loss_trace(site, state, params, days, p, norm, restrict=True)
    main = joint.carbon_terms(d.obs, target.obs)
    aux = fit.loss_terms(y.prediction, target.end, norm, target.moisture, target.roots)
    hydro = flux_fit.losses(y, f, water)
    balance = ledger_fit.column_terms(d, column)
    balance = balance.at[-1].set(optax.huber_loss(jax.nn.relu(-d.min_step_mm) / 10.0).mean())
    limit, mae = limit_term(y.limit, identified)
    loss = main.mean() + emphasis * aux.mean() + hydro.mean() + weight * balance.mean()
    if supervise:
        loss = loss + limit
    stats = jnp.stack(
        (
            mae,
            d.min_step_mm.min(),
            d.negative_steps.sum(),
            jnp.max(jnp.abs(d.water_residual)),
            jnp.max(jnp.abs(d.carbon.balance)),
            d.obs[:, 0].sum(),
            d.obs[:, 1].sum(),
            d.obs[-1, 2],
            d.obs[-1, 3],
        )
    )
    return loss, (jnp.concatenate((main, aux, hydro, balance, limit[None])), stats)


def load_fit(folder, which=None):
    raw = (folder / "run.json").read_bytes()
    r = json.loads(raw)
    verify(
        r["kind"] == "bare_limit"
        and r["source"] == scripts(SOURCES)
        and r["experiment"]["restrict"] is True
        and r["experiment"]["beta_scale"] == BETA_SCALE
        and type(r["experiment"]["supervise"]) is bool
        and all(
            r[k] == r["contract"][k]
            for k in ("kind", "source", "network", "experiment", "roster", "physics", "starting")
        ),
        "bare model provenance",
    )
    step = r["completed"] if which is None else which
    verify(0 <= step <= r["completed"], "step")
    ck = r["checkpoints"][str(step)]
    verify(ck["file"] == f"weights-{step:05d}.npz", "checkpoint filename")
    p, norm = dry_fit.restore(folder / ck["file"], ck["sha"], r["network"])
    return p, norm, dict(report=sha(raw), step=step, weights=ck["sha"], network=r["network"])


class Bare(dry_assess.Dry):
    name = "bare_limit"
    sources = tuple(dict.fromkeys(dry_assess.Dry.sources + SOURCES))

    def __init__(self, folder, ck):
        self.p, self.norm, key = load_fit(folder, ck["step"])
        verify(key == ck, "weight receipt")
        self.restrict = True
        self.cache = {}


def run(args):
    proc, r, ds, begin = trainer.setup(args)
    verify(args.step is None and args.fit is not None, "expected a completed dry model")
    p, norm, start = dry_fit.load_fit(args.fit)
    parent = json.loads((args.fit / "run.json").read_bytes())
    verify(
        start == shared_assess.provenance(args.fit, None, ds.roster)
        and parent["days"] == ds.count
        and parent["network"] == r["network"]
        and parent["experiment"]["restrict"] is True,
        "dry initialization",
    )
    exp = dict(
        restrict=True, weight=parent["experiment"]["weight"], supervise=bool(args.supervise), beta_scale=BETA_SCALE
    )
    r.update(
        source=scripts(SOURCES),
        kind="bare_limit",
        starting=start,
        arms=list(fit.FIT_ARMS),
        experiment=exp,
        recovery={},
        components=joint.TERMS + flux_fit.WATER_TERMS + ledger_fit.TERMS + ("limit",),
        summary=(
            "limit_mae",
            "min_step_mm",
            "negative_steps",
            "max_water_residual",
            "max_live_residual",
            "gpp",
            "npp",
            "last_agb",
            "last_bgb",
        ),
    )
    tasks = list(trainer.steps(ds, args.epochs, args.seed, args.batch))
    fn = partial(objective, emphasis=args.emphasis, weight=exp["weight"], supervise=exp["supervise"])
    trainer.train(
        args,
        proc,
        r,
        ds,
        (p, norm),
        Examples(ds, r["recovery"]),
        fn,
        tasks,
        begin,
        sources=SOURCES,
        restore=dry_fit.restore,
        load_fit=load_fit,
    )


if __name__ == "__main__":
    parser = trainer.inputs(argparse.ArgumentParser(description=__doc__))
    parser.add_argument("--supervise", type=int, choices=(0, 1), required=True)
    run(parser.parse_args())
