"""Study observation errors along physical perturbations, using training sites alone.

Observation-space directions are offline labels. They never enter the daily
network, parameter arguments, independent forecast or physical equations.
"""

import argparse
from functools import partial
from pathlib import Path
from typing import NamedTuple

import numpy as np

from . import daily_inverse as inverse
from . import daily_joint as joint
from . import rooted_span, shared_fit, shared_transfer
from .delivery_capture import sha, verify
from .fit_water import scripts

SOURCES = tuple(dict.fromkeys(rooted_span.SOURCES + ("daily_inverse", "shared_transfer", "projection_fit")))
MODES = ("control", "all", "projected")
PLAN = Path(__file__).with_name("V2_PILOT.md")
EXTRA = ("all_observations", "physical_subspace")
ARM_PAIRS = (("vc110", "vc90"), ("slow_plus", "slow_minus"))
WEIGHT = 0.1
SPLIT = 1095
NOBS = 78


class Reference(NamedTuple):
    sigma: np.ndarray
    basis: np.ndarray


def subspace(matrix):
    """Return orthonormal axes with zero padding when a direction vanishes."""
    a = np.asarray(matrix, dtype=np.float64)
    verify(a.shape == (NOBS, 2) and np.isfinite(a).all(), "two finite physical response vectors")
    u, s, _ = np.linalg.svd(a, full_matrices=False)
    rank = int(np.sum(s > s[0] * max(a.shape) * np.finfo(a.dtype).eps))
    u[:, rank:] = 0.0
    return u, dict(rank=rank, singular=s.tolist())


def segments(obs):
    a = np.asarray(obs)
    verify(a.shape == (2 * SPLIT, 6) and np.isfinite(a).all(), "six-year observation series")
    return np.stack([shared_transfer.project(segment) for segment in np.split(a, 2)])


def reference(values):
    """One frozen base scale and two secants for each nonoverlapping three-year window."""
    verify(set(values) == set(shared_fit.fit.FIT_ARMS), "five training arms only")
    seq = {arm: segments(obs) for arm, obs in values.items()}
    sigma = np.stack([inverse.normalize(window) for window in seq["base"]])
    verify(np.isfinite(sigma).all() and np.all(sigma > 0), "nominal scales")
    response = np.stack([(seq[plus] - seq[minus]) / sigma for plus, minus in ARM_PAIRS], axis=-1)
    pairs = [subspace(a) for a in response]
    basis = np.stack([u for u, _ in pairs])
    return Reference(sigma, basis), dict(
        windows=[detail for _, detail in pairs],
        scale_sha=sha(sigma.tobytes()),
        basis_sha=sha(basis.tobytes()),
    )


def axis_labels(dataset, site):
    return reference({arm: dataset.read(site, arm)[2] for arm in shared_fit.fit.FIT_ARMS})


def penalties(obs, truth, ref):
    import jax.numpy as jnp

    if obs.shape != (2 * SPLIT, 6) or truth.shape != obs.shape:
        raise ValueError("continuous six-year observations required")
    if ref.sigma.shape != (2, NOBS) or ref.basis.shape != (2, NOBS, 2):
        raise ValueError("two matched reference windows required")
    errors = inverse.observe(obs - truth).reshape((2, NOBS)) / ref.sigma
    coefficients = jnp.einsum("wij,wi->wj", ref.basis, errors)

    def cost(v):
        return (jnp.sqrt(1 + jnp.sum(v * v, axis=1) / NOBS) - 1).mean()

    return jnp.stack((cost(errors), cost(coefficients)))


def original(d, pred, target, norm):
    """Retain the five carbon and ten hydrometeorological terms of rooted_fit.coupled."""
    import jax.numpy as jnp

    from . import rooted_boundary

    main = joint.carbon_terms(d.obs, target.obs)
    aux = rooted_boundary.losses(pred, target.end, norm, target.moisture, target.roots)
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
    return main.mean() + aux.mean(), (jnp.concatenate((main, aux)), stats)


def objective(p, norm, site, state, params, days, target, ref, *, mode):
    import jax.numpy as jnp

    from . import rooted_model

    verify(mode in MODES, "unknown projection objective")
    _, (daily, pred, _) = rooted_model.integrate(site, state, params, days, p, norm, trace=True, remat=True)
    loss, (terms, stats) = original(daily, pred, target, norm)
    extra = penalties(daily.obs, target.obs, ref)
    if mode != "control":
        loss = loss + WEIGHT * extra[EXTRA_INDEX[mode]]
    return loss, (jnp.concatenate((terms, extra)), stats)


EXTRA_INDEX = {"all": 0, "projected": 1}


def matched(args):
    """All comparisons start fresh at the identical first-round checkpoint."""
    verify(
        args.fit is not None
        and args.step is None
        and args.prefix is None
        and args.years == 6
        and args.batch == 2
        and args.epochs == 4
        and args.seed == 17
        and args.rate == 0.00005
        and args.emphasis == 1,
        "use the fixed, full-roster pilot schedule",
    )
    proc, record, data, begin = shared_fit.setup(args)
    verify(len(data.roster["rows"]) == 32 and len(data.rows) == 29, "original training roster")
    p, norm, origin = rooted_span.start(args.fit, data.roster, record["network"])
    record.update(starting=origin, arms=list(shared_fit.fit.FIT_ARMS))
    return proc, record, data, begin, (p, norm)


def train(args):
    from . import rooted_boundary

    proc, record, data, begin, initial = matched(args)
    sources, plan = scripts(SOURCES), sha(PLAN.read_bytes())
    axes = {}
    metadata = {}
    for site in data.rows:
        axes[site], metadata[site] = axis_labels(data, site)
    record.update(
        kind="rooted_observation_pilot",
        source=sources,
        experiment=dict(mode=args.mode, plan=plan, weight=WEIGHT, axes=metadata),
        components=joint.TERMS[:5] + rooted_boundary.TERMS + EXTRA,
        summary=joint.SUMMARY,
    )

    def get(site, arm):
        return *data.coupled(site, arm), axes[site]

    def recheck():
        verify(sha(PLAN.read_bytes()) == plan, "protocol changed")
        rooted_span.starting_receipt(args.fit, data.roster, record["network"])
        return shared_fit.data.roster(args.panel, "train")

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
    p = shared_fit.inputs(argparse.ArgumentParser(description=__doc__))
    p.set_defaults(batch=2, case_cache=32, save_every=36)
    return p


if __name__ == "__main__":
    cli = parser()
    cli.add_argument("--mode", required=True, choices=MODES)
    train(cli.parse_args())
