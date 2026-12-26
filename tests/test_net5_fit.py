"""Pre-registered, single-contrast training checks independent of local caches."""

import numpy as np
import pytest

from research.monthly_coarse_graining import joint_plan as plan
from research.monthly_coarse_graining import net5_common as study
from research.monthly_coarse_graining import net5_fit as fit
from research.monthly_coarse_graining import net5_loss as loss


def test_changes_uses_two_stocks_all_46_windows_and_cold_zero():
    daily = np.zeros((18250, 6))
    daily[:, :2] = 900
    daily[:-1:365, 2:4] = 800
    daily[364::365, 2:4] = np.arange(1, 51)[:, None] * [2, -0.5]
    true = np.tile([10, -2.5], (46, 1))
    np.testing.assert_array_equal(loss.changes(daily), true)
    daily[4 * 365 - 1, 2] += 7
    true[4, 0] -= 7
    daily[-1, 3] += 1
    true[-1, 1] += 1
    np.testing.assert_array_equal(loss.changes(daily), true)
    for bad in (daily[365:], daily[:, :4]):
        with pytest.raises(ValueError):
            loss.changes(bad)


def test_scales_only_depend_on_this_teacher_and_huber_is_signed():
    y = np.zeros((18250, 6))
    y[364::365, 2] = np.arange(1, 51) * 2
    for x in (y, y * 0, -y):
        extra, scale = loss.increments(x, y)
        np.testing.assert_allclose(scale, [1, 0.25])
        z = abs(x[-1, 2] - y[-1, 2]) / 10
        np.testing.assert_allclose(extra, [max(0, z - 0.5), 0])
    x = y.copy()
    x[-1, 3] = -0.125
    np.testing.assert_allclose(loss.increments(x, y)[0], [0, 0.125 / 46], rtol=1e-6)


def test_growth_gradient_touches_both_year_endpoints():
    import jax
    import jax.numpy as jnp

    y = jnp.zeros((18250, 6))
    x = y.at[10 * 365 - 1, 2].set(0.125)
    g = jax.grad(lambda z: loss.increments(z, y)[0].mean())(x)
    goal = np.zeros(y.shape)
    goal[np.array([5, 10, 15]) * 365 - 1, 2] = np.array([-1, 2, -1]) / 46
    np.testing.assert_allclose(g, goal, rtol=1e-6)
    assert loss.WEIGHT == 0.2


def test_d7_schedule_and_exposure_are_pinned():
    rows = {
        r["site"]: dict(
            site=r["site"], group=r["group"], strict=r["original_pass"] == "1", train=True, supervision=True
        )
        for r in study.table("USE")
        if r["fit_allowed"] == "1"
    }
    pools, order = fit.design(rows)
    assert tuple(pools[0]) == plan.OLD and tuple(pools[1]) == study.TRAIN
    assert len(order) == 280 and not set(study.TRAIN).intersection(plan.UNSEEN)
    for start, seed, pool, epochs in ((0, 20261226, pools[0], 14), (140, 20261227, pools[1], 10)):
        rng = np.random.default_rng(seed)
        assert order[start : start + 140] == [
            [start // 140, i + 1, s] for i in range(epochs) for s in rng.permutation(pool)
        ]
    with pytest.raises(ValueError):
        fit.design(dict(rows, **{plan.HARD: {}}))
    rows[plan.EXTRA[0]].update(train=False, supervision=False)
    with pytest.raises(ValueError):
        fit.design(rows)
