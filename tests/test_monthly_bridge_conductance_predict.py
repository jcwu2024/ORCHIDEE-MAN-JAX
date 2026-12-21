from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from research.monthly_coarse_graining import bridge_conductance_predict as m
from research.monthly_coarse_graining import rooted_boundary


def example():
    reset = jnp.r_[0.0, jnp.full(10, 0.1)]
    state = m.FirstState(jnp.arange(m.ORIGINAL, dtype=jnp.float64) / 200.0, jnp.array(0.65), jnp.array(0.011), reset)
    aux = m.b.State(jnp.arange(m.b.HIDDEN, dtype=jnp.float64) / 100.0, jnp.eye(11)[7])
    return state, aux


def test_packed_restart_preserves_independent_histories():
    f, a = example()
    first, aux = m.unpack(m.pack(f, a))
    for x, y in zip((*f, *a), (*first, *aux), strict=True):
        np.testing.assert_array_equal(x, y)
    with pytest.raises(ValueError, match="incomplete"):
        m.unpack(f.memory)
    state = m.rooted_model.State(None, m.pack(f, a), f.h, f.q, None, None, f.roots)
    np.testing.assert_array_equal(m.base_state(state).memory, f.memory)


def test_selection_preserves_coherent_supply_and_humidity_lag():
    f, a = example()
    t = jnp.arange(48) / 100.0
    soil = jnp.full((48, 11), 280.0)
    raw = m.daily_boundary.Fields(t, 0.006 + t / 100, 2 * t, soil, soil / 300)
    fix = m.b.Output(0.4 * t, 0.5 * t, soil / 400, a.roots, 2 * t, t, None, None, None)
    air = jnp.full_like(t, 0.008)
    for h, q in [(False, False), (True, False), (False, True), (True, True)]:
        z, r = m.select(raw, f.roots, fix, air, h, q)
        np.testing.assert_array_equal(z.humrel, fix.h if h else raw.humrel)
        np.testing.assert_array_equal(z.growth, fix.growth if h else raw.growth)
        np.testing.assert_array_equal(z.shumdiag, fix.profile if h else raw.shumdiag)
        np.testing.assert_array_equal(z.stempdiag, raw.stempdiag)
        np.testing.assert_array_equal(z.qsurf, air + fix.dq / 1000 if q else raw.qsurf)
        np.testing.assert_array_equal(r, a.roots if h else f.roots)
        incoming = m.daily_boundary.inlet(z, f.h, f.q)
        np.testing.assert_array_equal(incoming.humrel, jnp.r_[f.h, z.humrel[:-1]])
        np.testing.assert_array_equal(incoming.qsurf, jnp.r_[f.q, z.qsurf[:-1]])


def test_first_pass_uses_own_lag_and_conductance_derivative(monkeypatch):
    f, aux = example()
    p = rooted_boundary.initialize(43)
    unit = m.daily_boundary.Scale(0.0, 1.0)
    norm = m.daily_boundary.Norm(unit, unit, unit)
    head = m.Correction(m.b.initialize(43), norm, True, True)
    weather = jnp.arange(48 * 13, dtype=jnp.float64).reshape(48, 13) / 1000
    features = jnp.r_[jnp.arange(7) / 8.0, 1.0]
    day = SimpleNamespace(
        code=m.daily_boundary.encode(p, norm, weather), new_year=True, air=SimpleNamespace(qair=jnp.full(48, 0.011))
    )
    site = SimpleNamespace(initial_roots=f.roots)

    def photo(site, plant, air, tide, h, q):
        return m.daily_canopy.DailyCanopy(h, h * q * plant, h > 0)

    monkeypatch.setattr(m.daily_canopy, "evaluate", photo)

    def run(x, aux=aux):
        return m.boundary(site, x, None, day, weather, features, f, aux, p, norm, head)

    n, r, pred, z, first = run(2.0)
    expected = m.daily_boundary.inlet(pred.end, f.h, f.q)
    np.testing.assert_array_equal(first.gs, 2 * expected.humrel * expected.qsurf)
    np.testing.assert_array_equal(n.q, pred.end.qsurf[-1])
    np.testing.assert_array_equal(n.h, pred.end.humrel[-1])
    np.testing.assert_array_equal(z.roots, r.roots)
    # At year opening both root supports reset; the added memory remains.
    again = run(2.0, aux._replace(roots=f.roots))
    jax.tree.map(np.testing.assert_array_equal, again, (n, r, pred, z, first))

    def output(x):
        return run(x)[3].dq.mean()

    ad = jax.jvp(output, (2.0,), (1.0,))[1]
    fd = (output(2.00001) - output(1.99999)) / 2.0e-5
    assert abs(ad) > 1.0e-10
    np.testing.assert_allclose(ad, fd, atol=1.0e-9, rtol=1.0e-5)
