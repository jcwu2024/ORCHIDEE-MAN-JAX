"""Reconstruct the necessary D7C state prefix, with independent signed-forecast controls."""

import jax
import jax.numpy as jnp
import numpy as np

from research.monthly_coarse_graining import large_model, root_replay
from research.monthly_coarse_graining.delivery_capture import verify

from .. import eco_case, experiment
from . import inputs


def traced(case, p, norm):
    first = inputs.portion(case.days, 0)
    start, daily, pred = large_model.hybrid_first(case.site, case.column, case.params, case.seed, first, p, norm)
    rest = large_model.encode(p, norm, inputs.portion(case.days, slice(1, None)))

    def step(old, day):
        new, (row, y, x) = large_model.advance(case.site, old, case.params, day, p, norm, signed=True, trace=True)
        return new, (new, row, y, x.assimilate, x.gpp)

    _, (states, rows, ys, active, gpp) = jax.lax.scan(step, start, rest)
    states, rows, ys = jax.tree.map(
        lambda x, y: jnp.concatenate((x[None], y)), (start, daily, pred), (states, rows, ys)
    )
    # No invented half-hour rows on the inaugural day. No foliage, verified by hybrid_first.
    return dict(
        state=states,
        daily=rows,
        wet=ys.wet,
        amount=ys.amount,
        gate=ys.logit,
        h=ys.end.humrel,
        growth=ys.end.growth,
        living_active=active,
        living_gpp=gpp,
    )


def replay(entering, profile):
    """Independent readout of the *same* source recurrence on each nominal day."""

    def step(old, soil):
        new, (h, g) = root_replay._step(old, soil)
        return new, (new, h, g)

    return jax.vmap(lambda old, day: jax.lax.scan(step, old, day)[1])(entering, profile)


def starts(case, end):
    before = np.vstack((case.column.fast.soil.soil.roots, end[:-1]))
    before[365::365] = case.site.initial_roots
    return before


def audit(entering, roots, h, expected):
    before = np.concatenate((entering[:, None, :], roots[:, :-1]), axis=1)
    lost = (before != 0) & (roots == 0)
    verify(not ((before == 0) & (roots != 0)).any(), "intrayear root gain")
    verify(np.array_equal(roots[:, -1] != 0, expected != 0), "daily support")
    verify(not (lost.any(axis=2) & (h == 0)).any(), "all-dry support loss")
    dry = h == 0
    np.testing.assert_array_equal(before[dry], roots[dry])
    return dict(
        lost=(np.argwhere(lost) + 1).tolist(),
        dry_steps=int(dry.sum()),
        dry_days=int(dry.all(axis=1).sum()),
        reset_gains=(np.argwhere((expected[364] == 0) & (entering[365] != 0))[:, 0] + 1).tolist(),
        support_min=int((roots > 0).sum(axis=2).min()),
        root_error=eco_case.zero(roots[:, -1], expected),
    )


def compare(a, b):
    return [eco_case.zero(x, y) for x, y in zip(a.T, b.T, strict=True)]


def run(args, record):
    """Recover only d1..390 from the D7C network, never from any physical spin or D9 model."""
    src = inputs.Frozen(args.root, record)
    invoke = eco_case.execute(record)
    p, norm = src.weights()
    record["sites"] = {}
    for s in inputs.SITES:
        case = src.case(s)
        expected = src.forecast(s)
        phys = src.physical(s)
        data = jax.device_get(invoke("traced", traced, s, *eco_case.device(case, p, norm)))
        state, rows = data["state"], data["daily"]
        np.testing.assert_array_equal(state.clock, case.days.end_clock)
        np.testing.assert_array_equal(rows.active[1:], data["living_active"].sum(axis=1))
        np.testing.assert_allclose(rows.obs[1:, 0], data["living_gpp"].sum(axis=1), atol=1e-12, rtol=0)
        verify(np.all(rows.carbon.valid) and np.max(abs(rows.carbon.balance)) < 1e-8, "carbon")
        entering = starts(case, state.roots)
        profile = np.where(data["wet"] > 0, data["amount"], 0.0)
        roots, h, g = jax.device_get(invoke("replay", replay, s, *eco_case.device(entering, profile)))
        info = audit(entering, roots, h, state.roots)
        np.testing.assert_array_equal(data["gate"] > 0, h > 0)
        info.update(
            h_error=eco_case.zero(h, data["h"]),
            growth_error=eco_case.zero(g, data["growth"]),
            forecast=compare(rows.obs, expected),
            negative_days=int((rows.obs[:, 0] < 0).sum()),
            zero_days=int((rows.obs[:, 0] == 0).sum()),
            min_amount=float(data["amount"].min()),
            max_balance=float(abs(rows.carbon.balance).max()),
        )
        np.testing.assert_allclose(rows.obs, expected, rtol=0, atol=1e-9)
        if s == inputs.WARM:
            info["early"] = compare(rows.obs[:28], src.early()["cold_base"])
        origin = starts(case, phys["roots"])
        proots, ph, _ = jax.device_get(
            invoke("replay", replay, s + " physical", *eco_case.device(origin, phys["shumdiag"]))
        )
        pi = audit(origin, proots, ph, phys["roots"])
        pi.update(
            h_error=eco_case.zero(ph[:, -1], phys["next_humrel"]), zero_days=int((phys["gpp"].sum(axis=1) == 0).sum())
        )
        info["physical"] = pi
        data["entering"] = entering
        data["root_steps"] = roots
        data["physical_lost"] = (np.concatenate((origin[:, None], proots[:, :-1]), axis=1) != 0) & (proots == 0)
        data["physical_supply"] = phys["humrel"]
        data["physical_active"] = phys["active"]
        data["physical_daily_gpp"] = phys["gpp"].sum(axis=1)
        inputs.write(args.output, record, s, data)
        record["sites"][s] = info
        print(s, info["lost"], info["dry_steps"], info["forecast"], flush=True)
    src.finish()


if __name__ == "__main__":
    experiment.execute(run)
