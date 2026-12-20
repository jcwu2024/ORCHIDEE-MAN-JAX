"""Matched-pair training on the original five six-year arms of the rooted hybrid.

Each optimizer update sees two independent free trajectories with the same
initial state and forcing. Both arms are differentiated, even the baseline.
No supplemental labels, new stations or validation arrays enter this fit.
"""

import argparse
import json
import os
from pathlib import Path

import numpy as np

from . import checked_fit, daily_joint, projection_fit, shared_data, shared_fit, shared_score
from .compact_run import OBS
from .delivery_capture import sha, verify
from .fit_water import scripts

PLAN = Path(__file__).with_name("SCALING_R1_PROTOCOL.md")
PHYSICS = "6219279e75803ed1d36847771e56e18689a55001"
MODES = {"pair_zero": 0.0, "pair_delta": 0.1}
ARMS = ("base", "vc90", "vc110", "slow_minus", "slow_plus")
DAYS = 2190
CONTROL = ("021.0-111.0", "vc110")
SOURCES = tuple(dict.fromkeys(checked_fit.CHECKS + ("shared_score", "response_pair", "response_preflight")))
SUMMARY = ("GPP", "NPP", "final_AGB", "final_BGB", "zero", "false_zero", "missed_zero", "balance", "negative_days")


def schedule(sites, epochs, seed):
    """One base/shift pair per update. Keep one pass through all sites per round."""
    verify(len(set(sites)) == len(sites) and len(sites) and epochs > 0, "invalid station roster or epochs")
    rng = np.random.default_rng(seed)
    tasks = []
    for epoch in range(1, epochs + 1):
        order = {s: rng.permutation(ARMS[1:]).tolist() for s in sites}
        for i in range(4):
            for name in rng.permutation(sites).tolist():
                tasks.append((epoch, [(name, order[name][i])]))
    return tasks


def response_terms(predicted, physical):
    """Six equally weighted Huber terms in shared_score units, without delta division."""
    import jax
    import jax.numpy as jnp
    from optax import huber_loss

    if (
        predicted.shape != physical.shape
        or predicted.ndim != 3
        or predicted.shape[0] != 2
        or predicted.shape[2] != 6
        or not predicted.shape[1]
        or predicted.shape[1] % 365
    ):
        raise ValueError("expected a pair of full noleap years with six carbon outputs")
    error = (predicted[1] - predicted[0]) - (physical[1] - physical[0])
    stacked = jnp.stack((physical[0], error))
    flux = jnp.array([0, 1, 4, 5])
    stock = jnp.array(shared_score.STOCK)
    years = stacked[:, :, flux].reshape((-1, 365, 4))
    ids = jnp.asarray(daily_joint.MONTH)
    months = jax.vmap(lambda a: jax.ops.segment_sum(a, ids, num_segments=12, indices_are_sorted=True))(years)
    months = (months / jnp.asarray(np.bincount(daily_joint.MONTH))[:, None]).reshape((2, -1, 4))
    floor = jnp.asarray(shared_score.FLOOR)

    def losses(data, columns):
        scale = jnp.maximum(jnp.sqrt(jnp.mean(data[0] ** 2, axis=0)), floor[columns])
        return huber_loss(data[1] / scale).mean(axis=0)

    return (
        jnp.zeros(6, dtype=predicted.dtype)
        .at[flux]
        .set(losses(months, flux))
        .at[stock]
        .set(losses(stacked[:, 364::365, stock], stock))
    )


def pair(data, site, shift, weight):
    """Only parameters and reference targets differ. The supervised targets never enter integrate."""
    import jax

    verify(shift in ARMS[1:] and weight in MODES.values(), "not an ordinary pair")
    case = data.case(site)
    two = [data.coupled(site, arm) for arm in ("base", shift)]
    params = np.stack([x[2] for x in two])
    targets = jax.tree.map(lambda a, b: np.stack((a, b)), two[0][4], two[1][4])
    return case.site, case.state, case.days, params, targets, np.float64(weight)


def objective(p, norm, site, state, days, params, targets, weight):
    import jax
    import jax.numpy as jnp
    from jax.experimental import checkify

    from . import signed_rooted

    if params.shape != (2, 4) or targets.obs.shape != (2, DAYS, 6):
        raise ValueError("expected two six-year trajectories and four parameters each")

    def one(item):
        physical_params, target = item
        _, (d, pred, _) = signed_rooted.integrate(site, state, physical_params, days, p, norm, trace=True, remat=True)
        checkify.check(
            jnp.all(d.carbon.valid) & jnp.all(jnp.abs(d.carbon.balance) < 1e-8),
            "daily validity or live carbon balance failed",
        )
        loss, (parts, stats) = projection_fit.original(d, pred, target, norm)
        summary = jnp.concatenate((stats, (d.obs[:, 0] < 0).sum()[None]))
        return loss, parts, summary, d.obs

    losses, terms, summary, obs = jax.lax.map(one, (params, targets))
    delta = response_terms(obs, targets.obs)
    ordinary = (losses[0] + 4 * losses[1]) / 5
    value = ordinary + weight * delta.mean()
    parts = jnp.concatenate((terms.ravel(), delta))
    checkify.check(jnp.all(jnp.isfinite(parts)) & jnp.isfinite(value), "nonfinite paired loss")
    return value, (parts, summary.ravel())


def setup(args):
    verify(
        args.fit is not None
        and args.step is None
        and args.prefix is None
        and args.batch == 1
        and args.epochs == 10
        and args.years == 6
        and args.rate == 0.00025
        and args.emphasis == 1
        and args.seed == 17
        and os.getenv("PJRT_NPROC") == "1",
        "use the registered paired training schedule",
    )
    proc, record, data, begin = shared_fit.setup(args)
    from . import rooted_boundary

    verify(record["physics"] == PHYSICS and shared_fit.fit.FIT_ARMS == ARMS, "unexpected physical domain or arms")
    verify(len(data.rows) == 29 and len(data.roster["rows"]) == 32, "original 29 training sites required")
    p, norm, ck = rooted_boundary.load_fit(args.fit)
    verify(ck == checked_fit.start(args.fit, data.roster, record["network"]), "pretraining mismatch")
    record.update(
        starting=ck,
        arms=list(ARMS),
        kind="rooted_response_pair",
        source=scripts(SOURCES),
        plan=sha(PLAN.read_bytes()),
        components=[f"{a}_{k}" for a in ("base", "shift") for k in daily_joint.TERMS[:5] + rooted_boundary.TERMS]
        + ["response_" + k for k in OBS],
        summary=[f"{a}_{k}" for a in ("base", "shift") for k in SUMMARY],
    )
    tasks = schedule(list(data.rows), args.epochs, args.seed)
    verify(len(tasks) == 1160 and record["days"] == DAYS, "incomplete schedule")
    return proc, record, data, begin, (p, norm), tasks


def receipt(folder, record, tasks):
    raw = (folder / "run.json").read_bytes()
    check = json.loads(raw)
    verify(sha(raw) == json.loads((folder / "complete.json").read_bytes())["run"], "unverified preflight")
    for key in ("physics", "source", "plan", "starting", "roster", "network", "arms", "days", "components", "summary"):
        verify(check[key] == record[key], f"preflight contract changed {key}")
    verify(
        check["schedule"] == sha(json.dumps(tasks).encode())
        and check["pair"] == list(CONTROL)
        and check["rejected"]
        and check["max_abs"] <= 1e-8
        and check["n_gradient"] == 34512
        and check["effect_norm"] > 0,
        "training controls failed",
    )
    verify(sha((folder / "comparison.npz").read_bytes()) == check["comparison"], "preflight arrays changed")
    return sha(raw)


def train(args):
    proc, record, data, begin, initial, tasks = setup(args)
    from . import rooted_boundary

    verify(args.mode in MODES, "unregistered training mode")
    proof = receipt(args.preflight, record, tasks)
    weight = MODES[args.mode]
    record.update(experiment=dict(plan=record["plan"], preflight=proof, mode=args.mode, weight=weight))

    def get(site, shift):
        return pair(data, site, shift, weight)

    def recheck():
        verify(sha(PLAN.read_bytes()) == record["plan"], "plan changed")
        verify(receipt(args.preflight, record, tasks) == proof, "preflight changed")
        verify(checked_fit.start(args.fit, data.roster, record["network"]) == record["starting"], "origin changed")
        return shared_data.roster(args.panel, "train")

    shared_fit.train(
        args,
        proc,
        record,
        data,
        initial,
        get,
        checked_fit.preserve_checks(objective),
        tasks,
        begin,
        sources=SOURCES,
        recheck=recheck,
        restore=rooted_boundary.restore,
        load_fit=rooted_boundary.load_fit,
    )


def parser():
    cli = shared_fit.inputs(argparse.ArgumentParser(description=__doc__))
    cli.set_defaults(case_cache=32, save_every=29)
    return cli


if __name__ == "__main__":
    cli = parser()
    cli.add_argument("--mode", required=True, choices=MODES)
    cli.add_argument("--preflight", required=True, type=Path)
    train(cli.parse_args())
