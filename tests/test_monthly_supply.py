import jax
import jax.numpy as jnp
import numpy as np

from research.monthly_coarse_graining import daily_boundary as b
from research.monthly_coarse_graining import daily_fit, shared_fit, supply_fit


def test_shift_across_midnight_and_illuminated_days():
    with jax.enable_x64(True):
        z = jnp.full((4, 48), -2.0)
        h = jnp.zeros_like(z).at[0, 47].set(0.5)
        lit = jnp.zeros_like(z).at[0:3, 0].set(2.0)
        logits, wet = supply_fit.inlet(z, h, 0.3)
        assert wet[0, 0] and wet[1, 0] and not wet[2, 0]
        assert logits[0, 0] > 0 and logits[1, 0] < 0
        # Day 1 starts wet. Day 2 is incorrectly predicted dry. No light on day 4.
        loss, counts = supply_fit.interruption(z, h, lit, 0.3)
        np.testing.assert_array_equal(counts, [1, 0, 1])
        correct = z.at[0, 47].set(2.0)
        better, counts = supply_fit.interruption(correct, h, lit, 0.3)
        np.testing.assert_array_equal(counts, [1, 0, 0])
        assert np.all(better < loss)


def test_dark_day_and_daylight_gradients():
    with jax.enable_x64(True):
        z = jnp.full((3, 48), 1.0)
        for h in (z, 0.0 * z):
            for sw in (z, 0.0 * z):

                def value(x):
                    return supply_fit.interruption(x, h, sw, 0.0)[0].sum()

                val, grad = jax.value_and_grad(value)(z)
                assert np.isfinite(val) and np.isfinite(grad).all()
                if sw.sum() == 0:
                    assert val == 0 and np.all(grad == 0)
                elif h.sum() == 0:
                    assert grad[0, 2] > 0
                else:
                    assert grad[0, 2] < 0


def test_zero_weight_repeats_conditional_loss_and_gradient():
    with jax.enable_x64(True):
        n = 3
        p = b.initialize(17, 4, 5)
        norm = b.Norm(b.Scale(np.zeros(13), np.ones(13)), b.Scale(0.0, 0.001), b.Scale(np.full(11, 297.0), np.ones(11)))
        m = jnp.ones((n, 48))
        layers = jnp.ones((n, 48, 11))
        soil = jnp.ones((n, 11))
        target = b.Fields(0.4 * m, 0.02 * m, 0.6 * m, 297 * layers, 0.6 * layers)
        sample = daily_fit.Sample(
            jnp.ones(47), jnp.ones((n, 48, 13)), 0.018 * m, jnp.ones((n, 8)), target, 0.1 * soil, soil / 11
        )
        ref = jax.value_and_grad(lambda v: shared_fit.conditional_objective(v, norm, sample)[0])(p)
        got = jax.value_and_grad(lambda v: supply_fit.conditional(v, norm, sample, m, 0.0, weight=0.0)[0])(p)
        jax.tree.map(np.testing.assert_array_equal, got, ref)
