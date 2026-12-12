"""AD at the standalone daily-carbon entry used by the paper driver."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jax_orchidee.stomate.integration import (
    stomate_daily_prescribe_constraints_alloc_kill_gap_turnover_static_jit,
)
from scripts.dev import oracle_phase05_growth_conditions as growth


@pytest.fixture
def daily_inputs():
    return jax.tree.map(
        lambda value: value[:2].copy()
        if isinstance(value, np.ndarray) and value.shape and value.shape[0] == 6
        else value,
        growth.chain_inputs(),
    )


def _density(daily_inputs, veget_max):
    result = stomate_daily_prescribe_constraints_alloc_kill_gap_turnover_static_jit(
        **{
            **daily_inputs,
            "prescribe_inputs": {**daily_inputs["prescribe_inputs"], "veget_max": veget_max},
        }
    )
    return result.prescribe.ind.sum()


def test_daily_carbon_cover_keeps_continuous_jvp_and_vjp(daily_inputs):
    cover = jnp.asarray(daily_inputs["prescribe_inputs"]["veget_max"])
    direction = jnp.zeros_like(cover).at[:, 13].set(jnp.array([0.07, -0.025]))

    def objective(cover):
        return _density(daily_inputs, cover)

    primal = objective(cover)
    differentiated, tangent = jax.jvp(objective, (cover,), (direction,))
    reverse_primal, pullback = jax.vjp(objective, cover)
    (gradient,) = pullback(jnp.ones_like(reverse_primal))
    for step in (1e-3, 1e-4):
        difference = (objective(cover + step * direction) - objective(cover - step * direction)) / (2 * step)
        np.testing.assert_allclose(tangent, difference, rtol=1e-8, atol=0.0)
    assert np.isfinite(gradient).all()
    assert tangent != 0
    np.testing.assert_array_equal(differentiated, primal)
    np.testing.assert_array_equal(reverse_primal, primal)
    np.testing.assert_allclose(tangent, jnp.sum(gradient * direction), rtol=1e-13, atol=0.0)


def test_daily_carbon_mask_uses_current_cover_and_preserves_validation(daily_inputs):
    daily_inputs["phenology_inputs"]["pheno_model"] = ("none", "unsupported", *("none",) * 12)
    cover = jnp.asarray(daily_inputs["prescribe_inputs"]["veget_max"])

    def objective(cover):
        return _density(daily_inputs, cover)

    assert np.isfinite(jax.grad(objective)(cover)).all()
    with pytest.raises(NotImplementedError, match="PFT2:unsupported"):
        jax.grad(objective)(cover.at[1, 1].set(0.1))
    assert np.isfinite(jax.grad(objective)(cover)).all()
    with pytest.raises(ValueError, match="must have shape"):
        jax.grad(objective)(cover[0])
