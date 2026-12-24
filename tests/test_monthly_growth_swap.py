"""Boundary routing and clock checks for D4 process substitution."""

from types import SimpleNamespace

import jax.numpy as jnp
import numpy as np
import pytest

from research.monthly_coarse_graining import growth_swap, growth_swap_run, root_replay
from research.monthly_coarse_graining.daily_boundary import Fields, inlet


def boundary_fields(value):
    series = jnp.full(48, value)
    profile = jnp.full((48, 11), value)
    return Fields(series, series, series, profile, profile)


def test_moisture_routing_preserves_independent_diagnostic_channels():
    roots = jnp.zeros(11).at[1:3].set(0.5)
    predicted = boundary_fields(0.21)
    teacher = boundary_fields(0.41)
    pred = SimpleNamespace(end=predicted, roots=roots)
    new_roots, direct = growth_swap.substitute(pred, teacher, roots, 1)
    np.testing.assert_array_equal(new_roots, roots)
    np.testing.assert_array_equal(direct.shumdiag, teacher.shumdiag)
    np.testing.assert_array_equal(direct.humrel, predicted.humrel)
    np.testing.assert_array_equal(direct.growth, predicted.growth)
    _, routed = growth_swap.substitute(pred, teacher, roots, 2)
    _, h, g = root_replay.day(roots, teacher.shumdiag)
    np.testing.assert_array_equal(routed.humrel, h)
    np.testing.assert_array_equal(routed.growth, g)
    np.testing.assert_array_equal(routed.qsurf, predicted.qsurf)
    np.testing.assert_array_equal(routed.stempdiag, predicted.stempdiag)
    _, supply = growth_swap.substitute(pred, teacher, roots, 3)
    np.testing.assert_array_equal(supply.humrel, teacher.humrel)
    np.testing.assert_array_equal(supply.growth, teacher.growth)
    np.testing.assert_array_equal(supply.shumdiag, predicted.shumdiag)


def test_teacher_clock_phase_reconstructs_exact_daily_inlets():
    clocks = np.array([48, 96])
    first = SimpleNamespace(humrel=0.0, qsurf=0.001)
    case = SimpleNamespace(days=SimpleNamespace(end_clock=clocks), column=SimpleNamespace(fast=first))
    h = np.arange(96, dtype=np.float64).reshape(2, 48) / 96
    q = h * 0.02 + first.qsurf
    soil = np.full((2, 48, 11), 0.4)
    z = dict(
        clock=clocks, humrel=h, qsurf=q,
        next_humrel=np.array([h[1, 0], 1.0]), next_qsurf=np.array([q[1, 0], 0.02]),
        growth=np.full((2, 48), 0.5), stempdiag=300.0 + soil, shumdiag=soil,
    )
    outs = growth_swap_run.teacher_fields(case, z)
    ins = inlet(outs, np.r_[first.humrel, outs.humrel[0, -1]], np.r_[first.qsurf, outs.qsurf[0, -1]])
    np.testing.assert_array_equal(ins.humrel, h)
    np.testing.assert_array_equal(ins.qsurf, q)
    np.testing.assert_array_equal(ins.growth, z["growth"])
    with pytest.raises(AssertionError):
        growth_swap_run.teacher_fields(case, dict(z, next_humrel=np.roll(z["next_humrel"], 1)))
