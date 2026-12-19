from types import SimpleNamespace

import jax
import numpy as np

from research.monthly_coarse_graining import daily_boundary as net
from research.monthly_coarse_graining.train_attribution import (
    FACTORS,
    compare_fields,
    factorial,
    mask_of,
    select_fields,
    teacher_ends,
)


def test_teacher_end_fields_reconstruct_the_unmodified_source_entry_clock():
    h = np.arange(96.0).reshape(2, 48)
    q = (h + 1) / 1000
    growth = np.full((2, 48), 0.4)
    temp = np.full((2, 48, 11), 295.0)
    soil = np.full((2, 48, 11), 0.5)
    z = dict(
        humrel=h,
        qsurf=q,
        next_humrel=np.array([48.0, 96.0]),
        next_qsurf=np.array([0.049, 0.097]),
        growth=growth,
        stempdiag=temp,
        shumdiag=soil,
    )
    initial = SimpleNamespace(fast=SimpleNamespace(humrel=h[0, 0], qsurf=q[0, 0]))
    with jax.enable_x64():
        end = teacher_ends(z, initial)
        start_h, start_q = initial.fast.humrel, initial.fast.qsurf
        for i in range(2):
            row = jax.tree.map(lambda x: x[i], end)
            entry = net.inlet(row, np.asarray(start_h), np.asarray(start_q))
            np.testing.assert_array_equal(entry.humrel, h[i])
            np.testing.assert_array_equal(entry.qsurf, q[i])
            np.testing.assert_array_equal(entry.growth, growth[i])
            np.testing.assert_array_equal(entry.stempdiag, temp[i])
            np.testing.assert_array_equal(entry.shumdiag, soil[i])
            start_h, start_q = row.humrel[-1], row.qsurf[-1]


def test_factor_selection_groups_soil_and_leaves_unselected_fields_live():
    with jax.enable_x64():
        pred = net.Fields(*(np.asarray(i, dtype=float) for i in range(5)))
        truth = net.Fields(*(np.asarray(10 + i, dtype=float) for i in range(5)))
        np.testing.assert_array_equal(select_fields(pred, truth, mask_of(0)), pred)
        np.testing.assert_array_equal(select_fields(pred, truth, mask_of(15)), truth)
        np.testing.assert_array_equal(select_fields(pred, truth, mask_of(1 | 4 | 8)), [10, 1, 12, 13, 14])


def test_factorial_dividends_and_shapley_close_the_complete_error_reduction():
    def error(bits):
        direct = sum((i + 1) for i in range(4) if bits & (1 << i))
        synergy = 6 if bits & 3 == 3 else 0
        antagonism = -3 if bits & 13 == 13 else 0
        return 30 - direct - synergy - antagonism

    result = factorial({bits: error(bits) for bits in range(16)})
    assert result["singletons"] == dict(zip(FACTORS, [1, 2, 3, 4], strict=True))
    assert result["interactions"]["humrel+qsurf"] == 6
    assert result["interactions"]["humrel+growth+soil"] == -3
    assert result["shapley"] == dict(zip(FACTORS, [3, 5, 2, 3], strict=True))
    assert sum(result["shapley"].values()) == result["reduction"] == 13


def test_control_reports_raw_conductance_separately_and_enforces_discrete_identity():
    x = dict(obs=np.ones((2, 6)), clock=np.array([48, 96]), gs_sum=np.array([1e6, 2e6]))
    y = {k: v.copy() for k, v in x.items()}
    y["gs_sum"][0] += 1e-6
    result = compare_fields(x, y)
    assert result["failed"] == ["gs_sum"] and result["carbon_and_boundary_passed"]
    y["clock"][1] += 1
    result = compare_fields(x, y)
    assert not result["carbon_and_boundary_passed"]
