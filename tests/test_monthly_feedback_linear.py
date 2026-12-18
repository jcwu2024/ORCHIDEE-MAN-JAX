"""Synthetic checks of action-coordinate order and local response sampling."""

import numpy as np

from research.monthly_coarse_graining.causal_water import Soil
from research.monthly_coarse_graining.feedback_linear import compress, local_table, neighborhood, sinks
from research.monthly_coarse_graining.flux_replay import Flux


def test_local_table_has_moisture_and_actual_sink_columns():
    matrix = np.arange(264, dtype=float).reshape(12, 11, 2) / 30

    def teacher(state, surface, demand):
        x = np.stack([state.mc, sinks(state.us, demand[:, 0])], -1)
        y = np.einsum("ijk,njk->ni", matrix, x)[:, None] + surface[..., None]
        return state, Flux(y[..., :10], y[..., 10], y[..., 11])

    shape = (1, 48, 11)
    mc = np.full(shape, 0.25)
    # Entirely dry support must still have one-sided positive sink columns.
    us = np.zeros(shape)
    us[:, 1::2, 4] = 0.3
    requested = np.full(shape[:2], 0.2)
    net = np.full(shape[:2], 0.05)
    x = np.stack([mc, sinks(us, requested)], -1)
    flux = np.einsum("ijk,ntjk->nti", matrix, x) + net[..., None]
    sampled, jac, gap = local_table(teacher, Soil(mc, us, us), net, requested, flux, 1e-6, 1e-5)
    np.testing.assert_array_equal(sampled, x)
    np.testing.assert_allclose(jac, np.broadcast_to(matrix, jac.shape), atol=5e-8, rtol=0)
    assert gap < 1e-12


def test_sparse_rows_keep_neighbor_pairs_and_one_boundary_node():
    matrix = np.arange(264).reshape(1, 12, 11, 2)
    sparse = compress(matrix)[0]
    for row, pair in enumerate(neighborhood()):
        np.testing.assert_array_equal(sparse[row, 0], matrix[0, row, pair[0]])
        np.testing.assert_array_equal(sparse[row, 1], matrix[0, row, pair[1]] if row < 10 else 0)
