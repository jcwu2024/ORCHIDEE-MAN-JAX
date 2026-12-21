import jax
import jax.numpy as jnp
import numpy as np

from research.monthly_coarse_graining import bridge_budget as b


def fixture():
    w = jnp.ones(11) * 90.0
    scale = b.Scale(
        w,
        jnp.array([0.01, 0.4, 1.0, 1.4, 0.04, 2.0]),
        jnp.array([0.08, 0.9, 1.4, 1.5, 0.3, 6.0]),
        jnp.ones(11) * 2,
        6.0,
    )
    old = b.State(jnp.full(11, 0.2), jnp.r_[0.0, jnp.ones(10) * 0.1], jnp.array(0.27), jnp.array(-0.02))
    return scale, old


def test_matched_budget_schedule():
    for seed in b.SEEDS:
        entries = list(b.schedule(seed))
        assert len(entries) == 12 and sum(len(order) for _, order in entries) == b.STEPS
        assert sum(length * order.size * 5 for length, order in entries) == b.DAYS == 5080800
        for length, order in entries:
            np.testing.assert_array_equal(np.sort(order.ravel()), np.arange(58 * 1460 // length))
        for (l1, o1), (l2, o2) in zip(list(b.roll.schedule(seed)), entries[:8], strict=True):
            assert l1 == l2
            np.testing.assert_array_equal(o1, o2)


def test_daily_store_can_be_negative_and_can_decrease_with_capacity():
    scale, _ = fixture()
    raw = jnp.array([-0.1, 0.6, -0.2, 0.5, 0.0, -0.3])
    f = b.ledger_head(raw, scale, -0.01, 0.1)
    assert f[0] < 0 and f[1] < 0 and f[2] < 0 and np.all(f[3:] > 0)
    assert float(f[0] + f[1]) <= -0.01 + 1.0e-14
    f = b.ledger_head(raw.at[0].set(10.0), scale, 0.02, 0.006)
    assert f[0] == 0.006 and f[1] == 0.014


def test_initial_extra_input_no_effect_on_old_b8_and_closed_delivers_corrected_mc():
    s, state = fixture()
    parent = b.day.initialize(43)
    p = b.initialize(parent, s, 43)
    assert sum(x.size for x in jax.tree.leaves(p)) == 16733
    code = b.net.Code(jnp.full((48, 24), 0.2), jnp.linspace(0.05, 0.8, 72))
    plant = jnp.r_[jnp.ones(7) / 3.0, 0.0]
    expected = b.day.decode(parent, code, plant, state.mc, state.roots, state.h, True)
    _, raw = b.decode(p, s, code, plant, state, state.roots, 1.5, False)
    for left, right in zip(expected, raw.water, strict=True):
        np.testing.assert_array_equal(left, right)
    end, out = b.decode(p, s, code, plant, state, state.roots, 1.5, True)
    np.testing.assert_array_equal(end.mc, out.water.mc)
    np.testing.assert_array_equal(out.raw_mc, expected.mc)
    np.testing.assert_array_equal(out.water.h, expected.h)
    assert end.store == out.ledger[0]
    assert abs(float(out.residual)) < 1.0e-9
    assert not np.allclose(out.water.mc, raw.water.mc)


def test_exact_sum_and_distinct_penalty():
    scale, old = fixture()
    y = jnp.array([-0.08, -0.01, -0.02, 1.0, 1.0, 1.0])
    raw = b.settle(old.mc, y, old, scale, 1.0, False)
    assert abs(raw[2]) > 0.1
    new = b.settle(old.mc, y, old, scale, 1.0, True)
    assert abs(new[2]) < 1.0e-10 and abs(new[3] - raw[3]) < 1.0e-10
    np.testing.assert_allclose((new[0] - old.mc) @ scale.thickness + new[1].sum() - old.store, 1.0, atol=1.0e-10)
