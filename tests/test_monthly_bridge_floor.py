import jax.numpy as jnp
import numpy as np

from research.monthly_coarse_graining import bridge_floor, daily_boundary


def test_floor_uses_step_end_weather_and_preserves_other_outputs():
    air = jnp.asarray([0.014, 0.010, 0.025])
    qsurf = jnp.asarray([0.010, 0.022, 0.012])
    h = jnp.ones_like(qsurf) * 0.5
    g = h * 0.8
    t = jnp.ones((3, 11)) * 298
    w = jnp.ones_like(t) * 0.3
    y = daily_boundary.Fields(h, qsurf, g, t, w)
    off = bridge_floor.apply_floor(y, air, False)
    on = bridge_floor.apply_floor(y, air, True)
    np.testing.assert_array_equal(off.qsurf, qsurf)
    np.testing.assert_array_equal(on.qsurf, [0.014, 0.022, 0.025])
    for name in ("humrel", "growth", "stempdiag", "shumdiag"):
        np.testing.assert_array_equal(getattr(y, name), getattr(on, name))
    inlet = daily_boundary.inlet(on, jnp.asarray(0.8), jnp.asarray(0.009))
    np.testing.assert_array_equal(inlet.qsurf, [0.009, 0.014, 0.022])
    # Initial state can be below the first interval's weather. The caller
    # carries the last corrected value into the next day without recutting.
    tomorrow = daily_boundary.inlet(on, on.humrel[-1], on.qsurf[-1])
    np.testing.assert_array_equal(tomorrow.qsurf, [0.025, 0.014, 0.022])


def test_readback_reconstructs_all_step_ends_including_day_seam():
    air = np.linspace(0.01, 0.02, 96).reshape(2, 48)
    ends = air.copy()
    ends[1, -1] += 0.003
    initial = 0.005
    entry = np.r_[initial, ends.ravel()[:-1]].reshape(2, 48)
    np.testing.assert_array_equal(bridge_floor.step_ends(entry, ends[-1, -1]), ends)
    proof = bridge_floor.floor_check(entry, ends[-1, -1], air, initial)
    assert proof["negative"] == proof["below"] == 0
    assert proof["steps"] == 96 and proof["at_floor"] == 95
    assert proof["initial_q"] == initial
    # A too-low carried day seam is detected on the preceding source step.
    entry[1, 0] -= 0.002
    proof = bridge_floor.floor_check(entry, ends[-1, -1], air, initial)
    assert proof["below"] == 1


def test_q_error_uses_comparable_lit_and_physical_supply_masks():
    truth = np.array([[0.014, 0.013, 0.012, 0.011]])
    physical = dict(qsurf=truth, humrel=np.array([[1, 1, 0, 1]]))
    sw = np.array([[100, 100, 100, 0]])
    before = truth - 0.001
    after = truth.copy()
    report = bridge_floor.q_errors(physical, before, after, sw)
    assert [report[k]["steps"] for k in ("all", "light", "light_wet")] == [3, 2, 1]
    assert report["light"]["floor_mae"] == 0
    np.testing.assert_allclose(report["light"]["before_mae"], 1.0)
