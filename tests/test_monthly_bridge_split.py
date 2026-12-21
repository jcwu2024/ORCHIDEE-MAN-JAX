import jax.numpy as jnp
import numpy as np

from research.monthly_coarse_graining import bridge_split, bridge_swap, daily_boundary, root_replay, rooted_boundary


def test_split_profile_selects_physical_amount_only_for_true_wet_layers():
    roots = jnp.array([0.0, 0.5, 0.5] + [0.0] * 8)
    wet = jnp.tile(jnp.array([-1.0, 1.0, -1.0] + [-1.0] * 8), (48, 1))
    amount = jnp.full((48, 11), 0.5)
    profile = jnp.where(wet > 0, amount, 0.0)
    r, h, g = root_replay.day(roots, profile)
    fields = daily_boundary.Fields(h, jnp.full(48, 0.012), g, jnp.full((48, 11), 295.0), profile)
    pred = rooted_boundary.Prediction(fields, h, wet, amount, r, r)
    physical = jnp.zeros_like(profile).at[:, 2].set(0.8)
    truth = fields._replace(shumdiag=physical, qsurf=fields.qsurf * 2, stempdiag=fields.stempdiag + 5)

    for bits in range(8):
        end, used = bridge_split.substitute(pred, truth, roots, bridge_swap.mask(bits))
        mask = physical > 0 if bits & 1 else wet > 0
        wanted_amount = jnp.where(physical > 0, physical, amount) if bits & 2 else amount
        wanted = jnp.where(mask, wanted_amount, 0.0)
        new, new_h, new_g = root_replay.day(roots, wanted)
        np.testing.assert_array_equal(used.shumdiag, wanted)
        np.testing.assert_array_equal(end, new)
        np.testing.assert_array_equal(used.humrel, new_h)
        np.testing.assert_array_equal(used.growth, new_g)
        np.testing.assert_array_equal(used.qsurf, truth.qsurf if bits & 4 else fields.qsurf)
        np.testing.assert_array_equal(used.stempdiag, fields.stempdiag)
        if bits in bridge_split.OVERLAP:
            old_r, old_fields = bridge_swap.substitute(pred, truth, roots, bridge_swap.mask(bridge_split.OVERLAP[bits]))
            np.testing.assert_array_equal(old_r, end)
            for old, newfield in zip(old_fields, used, strict=True):
                np.testing.assert_array_equal(old, newfield)


def test_factorial_conditional_q_preserves_interactions():
    errors = {0: 10.0, 1: 8.0, 2: 9.0, 3: 6.0, 4: 9.0, 5: 6.0, 6: 10.0, 7: 2.0}
    result = bridge_split.factorial(errors)
    assert result["Q0"] == dict(G=2.5, P=1.5, GP=4.0)
    assert result["Q1"] == dict(G=5.5, P=1.5, GP=7.0)
    assert result["singletons"] == dict(G=2.0, P=1.0, Q=1.0)
    np.testing.assert_allclose(sum(result["shapley"].values()), 8.0)


def test_process_statistics_use_light_denominator_and_each_year_end():
    a = np.tile([4.0, 12.0, 6.0, 12.0, 3.0, 2.0], (2190, 1))
    a[364::365, 4] = np.arange(6)
    out = bridge_split.process_summary(a)
    assert out["light_gate_error"] == 1 / 3
    assert out["light_humrel_mae"] == 0.5
    assert out["growth_mae"] == 0.25
    assert out["root_layers"] == list(range(6))
