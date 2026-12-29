"""Check the actual partly accumulated STOMATE day at two snowy restarts.

Use the independently computed column at the cut. Neither a reference
output nor a trajectory from a different model is a restart input.
"""

import jax
import jax.numpy as jnp
import numpy as np
from jax.experimental import checkify

from research.monthly_coarse_graining import compact_package as pkg
from research.monthly_coarse_graining import compact_prepare as cp
from research.monthly_coarse_graining import negative_gpp
from research.monthly_coarse_graining.delivery_capture import verify

from .. import activity, phase_scan
from . import column


def continue_day(step, carry, frozen, prefix, rows, start):
    """Run only the missing slots, from the saved clock to midnight.

    Keep a dynamic loop even for the final interval. No branch inside its
    body and no update to the checkpoint before the first actual step.
    Unwritten integrands are explicitly invalid and never passed to physics.
    This is a restart diagnostic, not a reverse-mode training primitive.
    """

    def pending(v):
        empty = jnp.full((48 - v.shape[0], *v.shape[1:]), jnp.nan, dtype=v.dtype)
        return jnp.concatenate((v, empty))

    def advance(i, state):
        physical, _, inputs = state
        row = jax.tree.map(lambda a: jax.lax.dynamic_index_in_dim(a, i, keepdims=False), rows)
        next_state, (flux, ice) = step(physical, row)

        def write(a, v):
            return jax.lax.dynamic_update_index_in_dim(a, v, i, axis=0)

        return next_state, ice, jax.tree.map(write, inputs, flux)

    checkify.check((start == prefix.gpp.shape[0]) & (start > 0) & (start < 48), "bad prefix")
    end, ice, values = jax.lax.fori_loop(start, 48, advance, (carry, frozen, jax.tree.map(pending, prefix)))
    for a in values:
        checkify.check(jnp.all(jnp.isfinite(a)), "missing half hour")
    return (end, ice), values


def tail(site, state, params, prefix, air, snowfall, dayno, clock):
    """Finish the interrupted day. Annual initialization, if any, already happened."""
    col = state.column
    n = prefix.gpp.shape[0]
    if not 0 < n < 48 or air.temp_air.shape[0] != 48:
        raise ValueError("partial day")
    checkify.check((state.clock % 48 == n) & (state.clock + 48 - n == clock), "restart time")

    def advance(carry, row):
        pair, active = carry
        wind, precip, d = row
        pair, (forcing, ledger, ice, _, _) = phase_scan.interval(
            site, col.plant, col.inundation, pair, wind, observe=False, snowfall=precip
        )
        active = activity.update(site, pair[0].thermal.ptn, active, d)
        checkify.check(
            (jnp.abs(ledger.soil) < 1e-8)
            & (jnp.abs(ledger.canopy) < 1e-8)
            & (jnp.abs(ledger.evaporation) < 1e-8)
            & (jnp.abs(ledger.energy) < 1e-7),
            "resumed water or energy",
        )
        return (pair, active), (forcing, ice)

    carry = ((col.fast, state.liquid, state.pack), state.active)
    (last, ice), inputs = continue_day(advance, carry, state.frozen, prefix, (air, snowfall, dayno), state.clock % 48)
    ((fast, liquid, pack), active) = last
    plant, diag = negative_gpp.carbon_step(col.plant, inputs, params, site.geometry)
    checkify.check(diag.valid & (jnp.abs(diag.balance) < 1e-8), "resumed carbon")
    end = activity.State(cp.Column(fast, plant, col.inundation, clock), liquid, ice, active, pack)
    return end, dict(flux=inputs, carbon=diag)


def decode(fields, clock, prototype):
    state = {k.removeprefix("state."): v for k, v in fields.items() if k.startswith("state.")}
    state = activity.restore(state, clock, prototype, within_day=True)
    n = clock % 48
    prefix = cp.c.CompactCarbonForcing(*(fields["prefix." + k] for k in cp.c.CompactCarbonForcing._fields))
    verify(len(fields) == len(pkg.flatten(state)) + len(prefix), "partial restart keys")
    for i, v in enumerate(prefix):
        verify(
            v.shape == ((n,) if i < 3 else (n, 11)) and v.dtype == np.float64 and np.isfinite(v).all(),
            "partial day forcing",
        )
    return state, prefix


def cuts(mass, ends, first_k, last_k):
    """Select the prescribed event, not other storms in the 28-day execution block."""
    clock = np.asarray(ends)[:, None] - 47 + np.arange(48)
    verify(clock.shape == mass.shape and np.isfinite(mass).all(), "snow timeline")
    inside = (clock >= first_k) & (clock <= last_k)
    np.testing.assert_array_equal(clock[inside], np.arange(first_k, last_k + 1))
    active = np.argwhere(inside & (mass > 0))
    verify(
        len(active) > 1 and active[0, 0] == active[-1, 0] and np.all(np.diff(active[:, 1]) == 1),
        "expected one short intraday event in target window",
    )
    verify(0 < active[0, 1] and active[-1, 1] < 47, "need both clear and snowy steps within one day")
    return active, clock[(mass > 0) & ~inside]


def audit(out, log, first, invoke, site, params, data, daily, trace):
    mass = np.asarray(trace["snow_mass"])
    _, first_k, last_k = column.WINDOWS[log["arm"]]
    active, other_clocks = cuts(mass, data.end_clock, first_k, last_k)
    log["other_snow_steps_in_block"] = other_clocks.tolist()
    i = int(active[0, 0])
    verify(i + 1 < len(data.end_clock), "need the following day")
    day = jax.tree.map(lambda v: np.asarray(v[i]), data)
    snap = jax.tree.map(lambda v: np.asarray(v[i]), trace["snapshot"])

    def frame(n, plant):
        k = day.end_clock - (48 - n)

        def pick(v):
            return v[n - 1]

        col = cp.Column(jax.tree.map(pick, snap["fast"]), plant, pick(snap["inundation"]), k)
        return activity.State(
            col,
            trace["liquid"][i, n - 1],
            trace["frozen"][i, n - 1],
            jax.tree.map(lambda x: x[i, n - 1], trace["active_layer"]),
            jax.tree.map(pick, snap["pack"]),
        )

    end_plant = jax.tree.map(lambda v: v[i + 1, 0], trace["snapshot"]["plant"])
    target = dict(state=frame(48, end_plant), flux=snap["forcing"], carbon=jax.tree.map(lambda v: v[i], daily.carbon))
    controls = []
    for j in (int(active[0, 1]), int(active[-1, 1])):
        n = j + 1
        verify(0 < n < 48, "expected snow inside the day")
        state = frame(n, jax.tree.map(lambda v: v[j], snap["plant"]))
        prefix = column.subset(snap["forcing"], 0, n)
        k = int(state.clock)
        saved = column.save(out, log, "snow-" + str(k), pkg.flatten(dict(state=state, prefix=prefix)))
        other, earlier = decode(saved, k, first)
        identical = column.bitwise(dict(state=state, prefix=prefix), dict(state=other, prefix=earlier))
        verify(not identical["bits_different"], "partial checkpoint changed")
        forcing = (day.air, day.precip_snow, day.dayno, day.end_clock)

        def finish(s, f):
            end, observed = invoke("tail" + str(n), tail, jax.device_put((site, s, params, f, *forcing)))
            return dict(state=end, **observed)

        memory = finish(state, prefix)
        load = finish(other, earlier)
        controls.append(
            dict(
                clock=k,
                snow=float(state.pack.snow[0]),
                prefix=n,
                reload=column.bitwise(memory, load),
                continuous=column.bitwise(target, load),
                decoded=identical,
            )
        )
        print("snow reload", k, controls[-1]["continuous"]["bits_different"], flush=True)
    return controls
