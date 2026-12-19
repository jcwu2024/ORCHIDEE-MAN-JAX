"""Matched training on the source-signed daily domain. No teacher at inference."""

import json
from functools import partial
from pathlib import Path

from . import process_fit as process
from . import process_probe, shared_fit
from .delivery_capture import sha, verify
from .fit_water import scripts

SOURCES = tuple(dict.fromkeys(process.SOURCES + ("process_probe", "negative_gpp", "signed_rooted", "signed_fit")))
CHECKS = tuple(
    dict.fromkeys(SOURCES + ("signed_control", "negative_gpp_check", "leaf_tail_check", "rooted_span_check"))
)
PLAN = Path(__file__).with_name("V2_SIGNED_PLAN.md")
MODES = ("signed_control", "signed_process")


def draw_at_entry(stock, gpp, parts, resource, params):
    """Return the leaf debit from the original applicable branch, including exact zero."""
    import jax
    import jax.numpy as jnp

    from . import carbon_pilot, negative_gpp

    inputs = jnp.concatenate((gpp[None], parts, resource[None]))
    return jax.lax.cond(
        gpp < 0,
        lambda _: negative_gpp.negative_day(stock, gpp, parts, resource, params)[1].draw[0],
        lambda _: carbon_pilot.day(stock, inputs, params)[1].draw[0],
        operand=None,
    )


def conditional(site, params, air, dawn, fields):
    import jax
    import jax.numpy as jnp
    from jax.experimental import checkify

    from . import compact_carbon as carbon

    photo = process_probe.light(site, air, dawn, fields.humrel, fields.qsurf)
    forcing = carbon.CompactCarbonForcing(photo, air.temp_air, fields.growth, fields.stempdiag, fields.shumdiag)

    def step(item):
        plant, f = item
        gpp, _, _, _, _, above, roots, _ = carbon.fold(f, params[1], site.geometry.root_weights)
        parts = carbon.maintenance_parts(plant.carbon[:12], above, roots)
        draw = draw_at_entry(plant.carbon, gpp, parts, plant.resource, params[2:])
        return jnp.stack((gpp, draw))

    values = jax.lax.map(jax.checkpoint(step), (dawn, forcing))
    checkify.check(jnp.isfinite(values).all(), "nonfinite signed conditional budget")
    return values


def objective(p, norm, site, state, params, days, target, dawn, draw, *, mode):
    import jax.numpy as jnp

    from . import signed_rooted

    verify(mode in MODES, "signed objective")
    _, (d, pred, _) = signed_rooted.integrate(site, state, params, days, p, norm, trace=True, remat=True)
    loss, (parts, stats) = process.pilot.original(d, pred, target, norm)
    fields = process.inlets(pred.end, state.fast.humrel, state.fast.qsurf)
    values = conditional(site, params, days.air, dawn, fields)
    extra = process.terms(values, target.obs[:, 0], draw)
    if mode == "signed_process":
        loss = loss + process.WEIGHT * extra.mean()
    counts = jnp.stack(((d.obs[:, 0] < 0).sum(), (values[:, 0] < 0).sum()))
    return loss, (jnp.concatenate((parts, extra)), jnp.concatenate((stats, counts)))


def receipt(check, record, experiment):
    raw = (check / "run.json").read_bytes()
    r = json.loads(raw)
    verify(
        json.loads((check / "complete.json").read_bytes())["run"] == sha(raw)
        and r["source"] == scripts(CHECKS)
        and r["plan"] == sha(PLAN.read_bytes()),
        "signed preflight",
    )
    verify(
        r["experiment"] == experiment and r["roster"] == record["roster"] and r["starting"] == record["starting"],
        "different study",
    )
    verify(
        r["event"]["local"]["valid"]
        and r["event"]["local"]["gpp"] < 0
        and all(r["comparisons"][k]["max_abs"] <= 1e-8 for k in MODES),
        "preflight domains",
    )
    return dict(plan=r["plan"], signed_preflight=sha(raw), process=experiment)


def train(args):
    from . import rooted_boundary

    proc, record, data, begin, initial = process.pilot.matched(args)
    experiment, draws = process.receipt(args.preflight, record)
    meta = receipt(args.check, record, experiment)
    record.update(
        kind="rooted_signed_pilot",
        source=scripts(SOURCES),
        experiment=dict(**meta, mode=args.mode),
        components=process.daily_joint.TERMS[:5] + rooted_boundary.TERMS + process.TERMS,
        summary=process.daily_joint.SUMMARY + ("negative_days", "conditional_negative_days"),
    )

    def get(site, arm):
        item, _ = process.labels(data, site, arm)
        return *item, draws[site + "/" + arm]

    def recheck():
        verify(
            receipt(args.check, record, process.receipt(args.preflight, record)[0]) == meta, "signed control changed"
        )
        process.pilot.rooted_span.starting_receipt(args.fit, data.roster, record["network"])
        return process.shared_data.roster(args.panel, "train")

    tasks = list(shared_fit.steps(data, args.epochs, args.seed, args.batch))
    verify(len(tasks) == 292 and sum(len(keys) for _, keys in tasks) == 580, "training budget")
    shared_fit.train(
        args,
        proc,
        record,
        data,
        initial,
        get,
        partial(objective, mode=args.mode),
        tasks,
        begin,
        sources=SOURCES,
        recheck=recheck,
        restore=rooted_boundary.restore,
        load_fit=rooted_boundary.load_fit,
    )


def parser():
    cli = process.pilot.parser()
    cli.add_argument("--preflight", type=Path, required=True)
    return cli


if __name__ == "__main__":
    cli = parser()
    cli.add_argument("--mode", choices=MODES, required=True)
    cli.add_argument("--check", type=Path, required=True)
    train(cli.parse_args())
