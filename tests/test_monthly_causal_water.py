"""Local invariants of the texture-2 diagnostic, independent of the archive."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from research.monthly_coarse_graining.causal_audit import pack
from research.monthly_coarse_graining.causal_compare import GRID, recover, vector
from research.monthly_coarse_graining.causal_events import calendar, transitions
from research.monthly_coarse_graining.causal_water import estimate, fit, flux_features, support


@pytest.fixture(autouse=True)
def precision():
    with jax.enable_x64():
        yield


def test_active_nodes_and_water_limitation():
    dz = jnp.r_[0.0, 2.0 ** jnp.arange(10)]
    roots = jnp.r_[0.0, 0.5, 0.5, jnp.zeros(8)]
    wet, growth = support(jnp.full(11, 0.057 + 0.014 * 0.4), roots, dz, False)
    np.testing.assert_allclose(wet.roots, roots)
    np.testing.assert_allclose(wet.us, roots * 0.5)
    np.testing.assert_allclose(growth, 0.4)
    dry, _ = support(jnp.full(11, 0.05), roots, dz, False)
    np.testing.assert_array_equal(dry.us, 0)
    np.testing.assert_array_equal(dry.roots, roots)
    clipped, _ = support(wet.mc, roots, dz, True)
    np.testing.assert_array_equal(clipped.us, 0)


def test_zero_conductance_and_rain_bound():
    met = jnp.array([300.0, 1000.0, 0.01, 200.0, 0.02, 1.0, 0.03, 420.0, 26.0])
    mc = jnp.full(11, 0.06)
    x, y = flux_features(0.0, met, mc)
    tr, net = estimate((jnp.ones(8), jnp.ones(5) * 10), (x, y), met[6])
    assert tr == 0 and net == pytest.approx(0.03)
    tr, net = estimate((jnp.ones(8) * -1, jnp.ones(5) * -1), flux_features(0.002, met, mc), met[6])
    assert tr == 0 and net < 0


def test_month_diagnostic_inputs_default_to_zero():
    x = np.ones((28, 48, 9))
    packed = pack(x)
    assert packed.shape == (31, 48, 11)
    np.testing.assert_array_equal(packed[:28, :, :9], x)
    np.testing.assert_array_equal(packed[28:], 0.0)
    np.testing.assert_array_equal(packed[:, :, 9:], 0.0)
    with pytest.raises(ValueError):
        pack(x[:0])


def test_calibration_uses_separate_fluxes():
    rng = np.random.default_rng(9)
    x, y = rng.normal(size=(64, 3)), rng.normal(size=(64, 4))
    tr, net = x[:, 1], y[:, 3]
    a, b = fit((x, y), tr, net)
    np.testing.assert_allclose(x @ a, tr, atol=0.01)
    np.testing.assert_allclose(y @ b, net, atol=0.01)
    np.testing.assert_array_equal(fit((x, y), tr, net * 0)[0], a)


def test_end_of_day_transition_controls():
    # Day six has no subsequent forecast and cannot supply a useful reset.
    assert transitions([14, 10, 10, 2, 2, 0]) == (2, 4)
    assert transitions([2, 2, 2]) == ()
    assert calendar(0) == ()
    assert calendar(1, days=7) == (4,)
    for count in range(11):
        dates = calendar(count)
        assert len(set(dates)) == count
        assert all(1 < day < 365 for day in dates)
    with pytest.raises(ValueError):
        calendar(6, days=7)


def test_inversion_calendar_and_baseline_offset():
    daily = [dict(day=d, GPP=1, NPP=2) for d in range(2, 91)]
    np.testing.assert_array_equal(vector(daily), [[30, 60], [28, 56], [31, 62]])
    truth = {v: np.full((3, 2), v) for v in GRID}
    guesses = {v: truth[v] + 1.0 for v in GRID}
    result = list(recover(truth, guesses))
    assert len(result) == 90
    assert all(x["chosen"] == x["goal"] and x["returned_sse"] == 0 for x in result if x["anchored"])
    assert all(x["chosen"] == min(GRID) for x in result if not x["anchored"])
    assert not any(x["chosen"] in (-1e-4, 1e-4) for x in result)
