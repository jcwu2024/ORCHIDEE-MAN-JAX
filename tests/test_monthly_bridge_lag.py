"""Causality and original process selection for the one-pass lagged hybrid."""

from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from research.monthly_coarse_graining import bridge_lag as model
from research.monthly_coarse_graining import daily_boundary as net
from research.monthly_coarse_graining import rooted_boundary, rooted_model


def fake_day(scale=1.0):
    rows = jnp.arange(48 * 24, dtype=jnp.float64).reshape((48, 24)) / 1000
    day = SimpleNamespace(
        code=net.Code(rows, jnp.zeros(72)),
        end_clock=jnp.int32(35088),
        air=SimpleNamespace(qair=jnp.full((48,), 0.012)),
    )
    fields = net.Fields(
        jnp.linspace(0.01, 0.94, 48),
        jnp.linspace(0.011, 0.02, 48),
        jnp.ones(48),
        jnp.ones((48, 11)),
        jnp.full((48, 11), 0.4),
    )
    pred = SimpleNamespace(end=fields)
    exchange = SimpleNamespace(gpp=scale * jnp.linspace(0, 1, 48), gsmean=scale * jnp.linspace(-1, 4, 48))
    old = rooted_model.State(None, jnp.zeros(96), jnp.asarray(0.24), jnp.asarray(0.014), 0.32, 35040, None)
    return day, pred, exchange, old


def test_shape_count_input_clock_and_blocked_canopy():
    p = model.initialize(rooted_boundary.initialize(43), 43)
    assert sum(v.size for v in jax.tree.leaves(p)) == 43267
    day, pred, x, old = fake_day()
    rows = model.history_rows(day, old, pred, x, True)
    np.testing.assert_array_equal(rows[:, 24], np.r_[old.humrel, pred.end.humrel[:-1]])
    np.testing.assert_allclose(rows[:, 25], np.arcsinh(1000 * (np.r_[old.qsurf, pred.end.qsurf[:-1]] - day.air.qair)))
    np.testing.assert_array_equal(rows[:, 26:37], pred.end.shumdiag)
    np.testing.assert_allclose(rows[:, 37], np.arctan(x.gsmean / 0.25))
    np.testing.assert_allclose(rows[:, 38], np.arcsinh(x.gpp / 0.25))
    water = model.history_rows(day, old, pred, x, False)
    np.testing.assert_array_equal(water[:, :37], rows[:, :37])
    np.testing.assert_array_equal(water[:, 37:], 0.0)
    np.testing.assert_array_equal(water, model.history_rows(day, old, pred, fake_day(5.0)[2], False))
    assert model.pool(p["lag"], rows).shape == (48,)
    with pytest.raises(ValueError):
        model.pool(p["lag"], rows[:-1])
    with pytest.raises(ValueError):
        model.injection(p, old.memory[:48])


@pytest.mark.parametrize("signed", [False, True])
def test_no_same_day_information_and_exactly_one_original_step(monkeypatch, signed):
    p = model.initialize(rooted_boundary.initialize(43), 43)
    day, pred, x, old = fake_day()
    calls = []

    def original(site, state, params, encoded, core, norm, *, trace):
        assert trace and state.memory.shape == (48,)
        calls.append((core["input"][1], core["decoder"][1]))
        return state._replace(clock=encoded.end_clock), (core["decoder"][1], pred, x)

    monkeypatch.setattr(model.signed_rooted if signed else model.rooted_model, "advance", original)
    for use in (False, True):
        end, d = model.advance(None, old, None, day, p, None, use, signed=signed)
        np.testing.assert_array_equal(d, p["m48"]["decoder"][1])
        assert end.memory.shape == (96,) and jnp.linalg.norm(end.memory[48:]) > 0
    assert len(calls) == 2
    p["lag"]["inject"] = jnp.eye(48, 168, k=144)

    def start(use):
        return model.advance(None, old, None, day, p, None, use, signed=signed)

    a, u = start(False)
    b, v = start(True)
    np.testing.assert_array_equal(u, v)
    assert not np.array_equal(a.memory[48:], b.memory[48:])
    assert not np.array_equal(model.injection(p, a.memory)["decoder"][1], model.injection(p, b.memory)["decoder"][1])
    assert len(calls) == 4


def test_feedback_gradient_and_canopy_ablation():
    day, pred, x, old = fake_day()
    p = model.initialize(rooted_boundary.initialize(71), 71)

    def value(a, enabled):
        actual = SimpleNamespace(gsmean=x.gsmean * a, gpp=x.gpp)
        rows = model.history_rows(day, old, pred, actual, enabled)
        return jnp.sum(model.pool(p["lag"], rows))

    grad = jax.grad(value)
    assert float(grad(1.0, False)) == 0
    h = 1e-5
    ad = grad(1.0, True)
    assert abs(ad) > 1e-4
    np.testing.assert_allclose(ad, (value(1 + h, True) - value(1 - h, True)) / (2 * h), rtol=1e-7, atol=1e-9)
