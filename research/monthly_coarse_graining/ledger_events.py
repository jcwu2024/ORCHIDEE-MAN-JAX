"""Two independent prescribed-demand tests of the single-tile water ledger.

Use recorded water forcing, potential evaporation and virtual evaporation
budget throughout. Only early daylight transpiration is perturbed; neither
energy nor the next-step bare evaporation limit feeds back into these tests.
"""

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from .causal_water import Soil, column
from .daily_decode_probe import split_light
from .delivery_capture import verify
from .flux_replay import uptake
from .water_ledger import encode, settle, weights

DAYS = (7, 100)


class Teacher(NamedTuple):
    soil: Soil
    growth: object
    under: object
    runoff: object
    drain: object
    balance: object
    proposal: object


def teacher_step(step, dz):
    w = weights(dz)

    def advance(state, xs):
        net, demand, budget, evapot = xs
        new, growth, tile, _, _ = step(state, net, demand)
        x = tile.solve
        sink = uptake(state.us, demand)
        labels = encode(
            dz,
            state.mc,
            net,
            sink,
            tile.infilt.mc[0],
            x.mc_after_mcl_update[0],
            x.dr_after_corr[0],
            budget,
            evapot,
        )
        runoff, drain = x.ru_ns_final[0], x.dr_ns_final[0]
        balance = jnp.dot(w, new.mc - state.mc) - net + sink.sum() + runoff + drain
        return new, Teacher(new, growth, x.under_mcr.is_under_mcr[0], runoff, drain, balance, labels.proposal)

    return advance


def _teacher(step, dz):
    advance = teacher_step(step, dz)

    def day(initial, net, demand, budget, evapot):
        return jax.lax.scan(advance, initial, (net, demand, budget, evapot))[1]

    return jax.jit(jax.vmap(day))


def _ledger(dz):
    def advance(state, xs):
        net, demand, proposal, evapot, bare, vegtot = xs
        out = settle(dz, state, net, demand, proposal, evapot, bare, vegtot)
        return out.soil, out

    def day(initial, net, demand, proposal, evapot, bare, vegtot):
        return jax.lax.scan(advance, initial, (net, demand, proposal, evapot, bare, vegtot))[1]

    return jax.jit(jax.vmap(day))


def _entry_supply(initial, after):
    return np.r_[initial.us.sum(), after.us[:-1].sum(-1)]


def _path_summary(initial, ref, out, late, w):
    """Compare supplies at step entry and root support at day exit."""
    h = _entry_supply(initial, out.soil)
    href = _entry_supply(initial, ref.soil)
    roots = out.soil.roots[-1] > 0.0
    roots_ref = ref.soil.roots[-1] > 0.0
    flip = (h > 1.0e-8) != (href > 1.0e-8)
    finite = all(np.isfinite(v).all() for v in jax.tree.leaves(out))
    stats = dict(finite=finite, infeasible_steps=int((~out.feasible).sum()))
    if finite:
        stats.update(
            peak_mc_error=float(np.max(abs(out.soil.mc - ref.soil.mc))),
            peak_humrel_error=float(np.max(abs(h - href))),
            all_gate_steps=int(flip.sum()),
            late_gate_steps=int((flip & late).sum()),
            late_gate_mismatch_steps=(np.flatnonzero(flip & late) + 1).tolist(),
            late_ref_open_steps=int(((href > 1.0e-8) & late).sum()),
            late_candidate_open_steps=int(((h > 1.0e-8) & late).sum()),
            end_ref_root_nodes=(np.flatnonzero(roots_ref) + 1).tolist(),
            end_candidate_root_nodes=(np.flatnonzero(roots) + 1).tolist(),
            end_root_mismatch_nodes=(np.flatnonzero(roots != roots_ref) + 1).tolist(),
            under_mismatch=int((out.under != ref.under).sum()),
            end_water_error_mm=float(w @ (out.soil.mc[-1] - ref.soil.mc[-1])),
            balance_max_mm=float(np.max(abs(out.balance))),
            balance_daily_mm=float(out.balance.sum()),
            teacher_balance_max_mm=float(np.max(abs(ref.balance))),
            peak_runoff_error_mm=float(np.max(abs(out.runoff - ref.runoff))),
            peak_drain_error_mm=float(np.max(abs(out.drain - ref.drain))),
        )
    return stats


def _crossing(step, dz, f):
    """Probe recorded April 10 step 35 with +1e-7 m3/m3 in node 8 only."""
    day, tick, node = 99, 34, 7
    initial = Soil(*(f[k][day, tick] for k in ("inlet_mc", "inlet_roots", "inlet_us")))
    net = f["ground"][day, tick] - f["bare"][day, tick]
    demand = f["transpir"][day, tick]
    sink = uptake(initial.us, demand)
    budget = f["tmcint"][day, tick] - f["tmc_dummy"][day, tick] - f["flux_bottom"][day, tick]
    evapot = f["potential"][day, tick]

    def calculate(mc):
        _, _, tile, _, _ = step(Soil(mc, initial.roots, initial.us), net, demand)
        label = encode(
            dz,
            mc,
            net,
            sink,
            tile.infilt.mc[0],
            tile.solve.mc_after_mcl_update[0],
            tile.solve.dr_after_corr[0],
            budget,
            evapot,
        )
        return (
            tile.coef_before_infilt.bin_i[0],
            tile.coef_after_infilt.bin_i[0],
            tile.infilt.qinfilt[0],
            label.proposal[7],
        )

    mc = jnp.asarray(initial.mc)
    before, after, infiltration, flow = jax.device_get(
        jax.jit(jax.vmap(calculate))(jnp.stack((mc, mc.at[node].add(1e-7))))
    )
    np.testing.assert_array_equal(before[0], f["before_bin_i"][day, tick])
    np.testing.assert_array_equal(after[0], f["after_bin_i"][day, tick])
    verify(before[0, node] != before[1, node] and after[0, node] != after[1, node], "April 10 bin crossing")
    return dict(
        doy=day + 1,
        step=tick + 1,
        node=node + 1,
        inlet_mc=float(mc[node]),
        mc_perturbation=1e-7,
        source_before_bin=int(f["before_bin_i"][day, tick, node]),
        source_after_bin=int(f["after_bin_i"][day, tick, node]),
        before_bins=before[:, node].tolist(),
        after_bins=after[:, node].tolist(),
        infiltration_mm=infiltration.tolist(),
        interface_7_mm=flow.tolist(),
        interface_7_change_mm=float(flow[1] - flow[0]),
        interface_7_finite_difference=float((flow[1] - flow[0]) / 1e-7),
    )


def events(f):
    """Report January 7 and April 10, 2002, from the 109 stage capture.

    The matched path encodes alpha, ten interfaces and drainage from its own
    altered teacher trajectory. The frozen path keeps the 12 measured original
    targets. Both use the recorded dummy budget and potential for b. No bare
    evaporation limit or canopy feedback is evaluated as an intervention result.
    """
    verify(jax.config.x64_enabled, "event replay requires x64")
    ii = np.asarray(DAYS) - 1
    dz, zz = (f[k][ii[0], 0] for k in ("dz", "zz"))
    w = np.asarray(weights(dz))
    initial = Soil(*(f[k][ii, 0] for k in ("inlet_mc", "inlet_roots", "inlet_us")))
    net = f["ground"][ii] - f["bare"][ii]
    np.testing.assert_allclose(net, f["flux_infilt"][ii] - f["flux_top"][ii], atol=1e-10, rtol=0)
    budget = f["tmcint"][ii] - f["tmc_dummy"][ii] - f["flux_bottom"][ii]
    potential, frac_bare, vegtot = (f[k][ii] for k in ("potential", "frac_bare", "vegtot"))
    demand = f["transpir"][ii]
    early, late = split_light(f["swdown"][ii])
    step = column(dz, zz, with_tile=True)
    teacher, ledger = _teacher(step, dz), _ledger(dz)

    labels = jax.vmap(jax.vmap(encode, in_axes=(None, 0, 0, 0, 0, 0, 0, 0, 0)), in_axes=(None, 0, 0, 0, 0, 0, 0, 0, 0))
    base = jax.device_get(
        labels(
            dz,
            f["inlet_mc"][ii],
            net,
            f["sink"][ii],
            f["infilt_mc"][ii],
            f["raw_mc"][ii],
            f["corrected_drain"][ii],
            budget,
            potential,
        )
    ).proposal
    results = dict(
        scope="109/2002 two prescribed-demand day windows, fixed ground/bare and virtual budget; no beta/energy feedback",
        baseline={},
        paths=[],
    )
    for pct in (100, 90, 110):
        altered = demand * np.where(early, pct / 100, 1.0)
        truth = jax.device_get(teacher(initial, net, altered, budget, potential))
        for i, day in enumerate(DAYS):
            if pct == 100:
                soil = jax.tree.map(lambda v: v[i], truth.soil)
                inlet = jax.tree.map(lambda v: v[i], initial)
                entry_h = _entry_supply(inlet, soil)
                gaps = {
                    key: float(abs(value - f[key][day - 1]).max())
                    for key, value in (
                        ("liquid", soil.mc),
                        ("roots", soil.roots),
                        ("uptake", soil.us),
                        ("vegstress", truth.growth[i]),
                        ("humrel", entry_h),
                        ("end_humrel", soil.us.sum(-1)),
                    )
                }
                verify(max(gaps.values()) < 1e-8, (day, gaps))
                np.testing.assert_array_equal(soil.roots > 0.0, f["roots"][day - 1] > 0.0)
                np.testing.assert_array_equal(entry_h > 1.0e-8, f["humrel"][day - 1] > 1.0e-8)
                np.testing.assert_array_equal(truth.under[i], f["under"][day - 1])
                gaps["peak_proposal_error"] = float(abs(truth.proposal[i, :, :12] - base[i, :, :12]).max())
                results["baseline"][str(day)] = gaps
        for path, proposal in (("matched", truth.proposal), ("frozen", base)):
            candidate = jax.device_get(ledger(initial, net, altered, proposal, potential, frac_bare, vegtot))
            for i, day in enumerate(DAYS):
                inlet, ref, out = jax.tree.map(lambda v: v[i], (initial, truth, candidate))
                stats = _path_summary(inlet, ref, out, late[i], w)
                results["paths"].append(dict(doy=day, pct=pct, path=path, **stats))
    results["apr10_bin_crossing"] = _crossing(step, dz, f)
    return results
