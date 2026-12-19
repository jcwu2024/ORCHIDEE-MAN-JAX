"""Propagate physical scan errors through reverse AD before updating weights."""

import json
from functools import partial
from pathlib import Path

from . import rooted_fit, shared_assess, shared_data, shared_fit
from . import signed_fit as signed
from .delivery_capture import sha, verify
from .fit_water import scripts

SOURCES = signed.SOURCES + ("checked_fit",)
CHECKS = SOURCES + ("check_order", "rooted_span_check")
PLAN = Path(__file__).with_name("V2_CHECKED_PLAN.md")
MODES = ("checked_control", "checked_process")
PRE = "118d5037162538b976e73694d39dc63459ebdd74f9f07c90c02da5dfccacb4e7"
WEIGHT_SHA = "260af5c1f08e09acbd3f9abbc718826f1f80e85f27a943a3778b0acf0777dd9c"
PHYSICAL_DRAW = "b67c26819e3b52a43c04034be49241f93c77df9d82290eb68c82ab63fd217024"
SIGNED_CHECK = "6d4956bda0ef604316e51e3320b4e098b4e1c8f06b97d20973f61ded4668f0cf"


def preserve_checks(function):
    """Materialize scan checks before AD. Surface failures at the checked caller."""
    from jax.experimental import checkify

    checked = checkify.checkify(function)

    def wrapper(*args):
        error, out = checked(*args)
        checkify.check_error(error)
        return out

    return wrapper


def objective(p, norm, site, state, params, days, target, dawn, draw, *, mode):
    import jax.numpy as jnp
    from jax.experimental import checkify

    from . import signed_rooted

    verify(mode in MODES, "checked objective")
    _, (d, pred, _) = signed_rooted.integrate(site, state, params, days, p, norm, trace=True, remat=True)
    checkify.check(
        jnp.all(d.carbon.valid) & jnp.all(jnp.abs(d.carbon.balance) < 1e-8),
        "daily validity or live carbon balance failed",
    )
    loss, (parts, stats) = signed.process.pilot.original(d, pred, target, norm)
    fields = signed.process.inlets(pred.end, state.fast.humrel, state.fast.qsurf)
    values = signed.conditional(site, params, days.air, dawn, fields)
    extra = signed.process.terms(values, target.obs[:, 0], draw)
    if mode == "checked_process":
        loss = loss + signed.process.WEIGHT * extra.mean()
    counts = jnp.stack(((d.obs[:, 0] < 0).sum(), (values[:, 0] < 0).sum()))
    return loss, (jnp.concatenate((parts, extra)), jnp.concatenate((stats, counts)))


def start(folder, roster, config):
    ck = shared_assess.provenance(folder, None, roster)
    metadata = json.loads((folder / "run.json").read_bytes())
    verify(
        ck == dict(step=1460, weights=WEIGHT_SHA, report=PRE, network=config)
        and metadata["kind"] == "rooted_conditional"
        and metadata["starting"] is None
        and metadata["source"] == scripts(rooted_fit.SOURCES)
        and metadata["days"] == 2190
        and sha((folder / metadata["checkpoints"]["1460"]["file"]).read_bytes()) == WEIGHT_SHA,
        "conditional start changed",
    )
    return ck


def labels(v, record):
    # The draw calculation uses physical states exclusively, independent of
    # either network initialization. Check the actual original receipt.
    packet = json.loads((v / "process_control" / "run.json").read_bytes())
    for key in ("physics", "roster", "arms", "days", "network"):
        verify(packet[key] == record[key], "physical targets: " + key)
    exp, draws = signed.process.receipt(v / "process_control", packet)
    meta = signed.receipt(v / "signed_check", packet, exp)
    verify(exp["preflight"] == PHYSICAL_DRAW and meta["signed_preflight"] == SIGNED_CHECK, "original controls changed")
    return meta, draws


def receipt(v, record):
    raw = (v / "check_order" / "run.json").read_bytes()
    r = json.loads(raw)
    verify(
        json.loads((v / "check_order" / "complete.json").read_bytes())["run"] == sha(raw)
        and r["source"] == scripts(CHECKS)
        and r["plan"] == sha(PLAN.read_bytes()),
        "check order verification changed",
    )
    meta, draws = labels(v, record)
    verify(
        meta == r["labels"]
        and r["roster"] == record["roster"]
        and r["pretraining"] == record["starting"]
        and r["failure"]["rejected"]
        and all(r["comparisons"][key]["max_abs"] <= 1e-8 for key in MODES),
        "scope or controls changed",
    )
    return dict(plan=r["plan"], preflight=sha(raw), labels=meta), draws


def train(args):
    from . import rooted_boundary

    verify(
        args.fit is not None
        and args.prefix is None
        and args.step is None
        and args.years == 6
        and args.batch == 2
        and args.epochs == 10
        and args.seed == 17
        and args.rate == 0.00025
        and args.emphasis == 1,
        "joint retraining schedule",
    )
    proc, r, data, begin = shared_fit.setup(args)
    p, norm, origin = rooted_boundary.load_fit(args.fit)
    verify(origin == start(args.fit, data.roster, r["network"]), "conditional weights")
    r.update(starting=origin, arms=list(shared_fit.fit.FIT_ARMS))
    meta, draws = receipt(args.pilot, r)
    r.update(
        kind="rooted_checked_joint",
        source=scripts(SOURCES),
        experiment=dict(**meta, mode=args.mode),
        components=signed.process.daily_joint.TERMS[:5] + rooted_boundary.TERMS + signed.process.TERMS,
        summary=signed.process.daily_joint.SUMMARY + ("negative_days", "conditional_negative_days"),
    )

    def get(site, arm):
        item, _ = signed.process.labels(data, site, arm)
        return *item, draws[site + "/" + arm]

    def recheck():
        verify(
            receipt(args.pilot, r)[0] == meta and start(args.fit, data.roster, r["network"]) == origin,
            "preflight or origin changed",
        )
        return shared_data.roster(args.panel, "train")

    tasks = list(shared_fit.steps(data, args.epochs, args.seed, args.batch))
    verify(len(tasks) == 730 and sum(len(keys) for _, keys in tasks) == 1450, "full original joint schedule")
    shared_fit.train(
        args,
        proc,
        r,
        data,
        (p, norm),
        get,
        preserve_checks(partial(objective, mode=args.mode)),
        tasks,
        begin,
        sources=SOURCES,
        recheck=recheck,
        restore=rooted_boundary.restore,
        load_fit=rooted_boundary.load_fit,
    )


if __name__ == "__main__":
    cli = signed.process.pilot.parser()
    cli.add_argument("--mode", choices=MODES, required=True)
    cli.add_argument("--pilot", type=Path, required=True)
    train(cli.parse_args())
