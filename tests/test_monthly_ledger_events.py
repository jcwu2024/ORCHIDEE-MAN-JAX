"""Local clock and same-stage replay checks for the prescribed-demand events."""

import json
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from research.monthly_coarse_graining.causal_water import Soil, column, support
from research.monthly_coarse_graining.ledger_events import _ledger, _path_summary, _teacher
from research.monthly_coarse_graining.water_ledger import weights


class Series(NamedTuple):
    soil: Soil
    under: object
    runoff: object
    drain: object
    balance: object
    feasible: object


def test_supply_uses_entry_clock_and_root_support_uses_day_exit():
    zero = np.zeros((4, 11))
    initial = Soil(np.zeros(11), np.zeros(11), np.ones(11))
    root = zero.copy()
    root[-1, 2] = 1
    candidate_root = zero.copy()
    candidate_root[-1, 3] = 1
    u = zero.copy()
    u[1, 1] = 1
    expected = Series(Soil(zero, root, u), np.zeros(4, bool), np.zeros(4), np.zeros(4), np.zeros(4), np.ones(4, bool))
    out = expected._replace(soil=Soil(zero, candidate_root, zero))
    stats = _path_summary(initial, expected, out, np.array([False, False, True, True]), np.ones(11))
    json.dumps(stats, allow_nan=False)
    assert stats["late_gate_mismatch_steps"] == [3]
    assert stats["all_gate_steps"] == 1
    assert stats["end_ref_root_nodes"] == [3]
    assert stats["end_candidate_root_nodes"] == [4]
    assert stats["end_root_mismatch_nodes"] == [3, 4]


def test_recomputed_step_labels_settle_their_own_teacher_trajectory():
    with jax.enable_x64():
        dz = jnp.r_[0.0, 2000.0 * 2.0 ** jnp.arange(10) / 1023.0]
        zz = dz.cumsum()
        soil, _ = support(jnp.full(11, 0.2), jnp.r_[0.0, jnp.full(10, 0.1)], dz, False)
        initial = jax.tree.map(lambda x: x[None], soil)
        net = jnp.array([[0.4, 0.0, -0.02]])
        demand = jnp.array([[0.05, 0.0, 0.1]])
        budget = jnp.array([[0.04, 0.0, 0.02]])
        evap = jnp.array([[0.08, 0.0, 0.1]])
        bare = jnp.full_like(net, 0.3)
        vegtot = jnp.ones_like(net)
        step = column(dz, zz, with_tile=True)
        truth = jax.device_get(_teacher(step, dz)(initial, net, demand, budget, evap))
        out = jax.device_get(_ledger(dz)(initial, net, demand, truth.proposal, evap, bare, vegtot))
        ref, candidate = jax.tree.map(lambda v: v[0], (truth, out))
        stats = _path_summary(
            jax.device_get(soil), ref, candidate, np.array([False, True, True]), np.asarray(weights(dz))
        )
        assert stats["finite"] and stats["infeasible_steps"] == 0
        assert stats["all_gate_steps"] == 0
        assert stats["end_root_mismatch_nodes"] == []
        assert stats["peak_mc_error"] < 1e-10
        assert stats["balance_max_mm"] < 1e-10
