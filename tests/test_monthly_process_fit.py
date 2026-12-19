from types import SimpleNamespace

import numpy as np
import pytest

from research.monthly_coarse_graining import process_control as control
from research.monthly_coarse_graining import process_fit as fit


def test_inlets_keep_previous_half_hour_across_year_and_preserve_step_end_soil():
    import jax

    from research.monthly_coarse_graining.daily_boundary import Fields

    h = np.arange(366 * 48, dtype=np.float64).reshape(366, 48)
    f = Fields(h, h + 5, 3 * h, h[..., None], h[..., None] * 0.5)
    with jax.enable_x64():
        x = fit.inlets(f, -1, -2)
        np.testing.assert_array_equal(x.humrel, h - 1)
        np.testing.assert_array_equal(x.qsurf.ravel(), np.r_[-2, (h + 5).ravel()[:-1]])
        assert x.humrel[365, 0] == f.humrel[364, -1]
        for i in (2, 3, 4):
            assert x[i] is f[i]
        with pytest.raises(ValueError, match="complete"):
            fit.inlets(f._replace(humrel=h[:, :-1]), -1, -2)


def test_process_loss_floors_and_gradient_match_independent_daily_oracle():
    import jax
    import jax.numpy as jnp

    gpp = np.array([0, 2, 1, 0.25])
    draw = np.array([0, 0.01, 0.0, 0.015])
    y = np.column_stack((gpp, draw))
    a = y + np.array([[0, 0], [0.3, -0.004], [-0.01, 0.025], [0.1, -0.008]])
    with jax.enable_x64():
        np.testing.assert_array_equal(fit.terms(y, gpp, draw), [0, 0])
        np.testing.assert_allclose(fit.terms(a, gpp, draw), control.oracle(a, gpp, draw), rtol=1e-12)
        v = np.random.default_rng(42).standard_normal(a.shape)
        grad = jax.grad(lambda z: fit.terms(z, gpp, draw).mean())(jnp.asarray(a))
        h = 1e-7
        fd = (control.oracle(a + h * v, gpp, draw) - control.oracle(a - h * v, gpp, draw)).mean() / (2 * h)
        np.testing.assert_allclose((grad * v).sum(), fd, rtol=1e-8)
        with pytest.raises(ValueError, match="paired"):
            fit.terms(a, gpp, draw[1:])


def test_half_hour_gate_detects_mask_change_below_absolute_tolerance_and_records_gs():
    z = dict(
        gpp=np.zeros((2, 48)),
        obs=np.zeros((2, 6)),
        carbon=np.zeros((2, 21)),
        active=np.zeros((2, 48), dtype=bool),
        gsmean=np.zeros((2, 48)),
    )
    x = SimpleNamespace(gpp=z["gpp"].copy(), assimilate=z["active"].copy(), gsmean=z["gsmean"] + 1e-7)
    budget = dict(
        carbon=z["carbon"], draw=np.zeros((2, 12)), **dict.fromkeys(("maintenance", "growth", "npp"), np.zeros(2))
    )
    values = np.zeros((2, 2))
    r = control.differences(values, x, budget, z)
    assert r["passed"] and not r["gs_passed"]
    x.gpp[0, 0] = 1.0e-14
    assert not control.differences(values, x, budget, z)["passed"]
    x.gpp[0, 0] = 0
    x.assimilate[1, 0] = True
    assert not control.differences(values, x, budget, z)["passed"]
    x.assimilate[1, 0] = False
    values[0, 1] = 1.1e-8
    assert not control.differences(values, x, budget, z)["passed"]
