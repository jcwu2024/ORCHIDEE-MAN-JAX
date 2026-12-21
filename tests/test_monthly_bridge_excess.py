"""Regression and gradient checks for the B7 predictor, with no station data."""

from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.flatten_util import ravel_pytree

from research.monthly_coarse_graining import bridge_excess as b
from research.monthly_coarse_graining import bridge_excess_cache as cache
from research.monthly_coarse_graining import daily_boundary as net


def inputs():
    rng = np.random.default_rng(10)
    return jnp.asarray(rng.normal(size=(7, 46))), jnp.asarray([0.0, 0.7, 0.0, 2.5, 0, 0, 0.001])


def test_slot_schedule_keeps_days_and_pairs():
    slots = b.slots(["a", "b"])
    for site in slots:
        np.testing.assert_array_equal(slots[site], b.slots(["b", "a"])[site])
        assert slots[site].shape == (2190, 2)
        assert (slots[site][:, 1] - slots[site][:, 0] == 24).all()
        assert set(slots[site].ravel()) == set(range(48))
    assert not np.array_equal(*slots.values())
    with pytest.raises(ValueError, match="duplicate"):
        b.slots(["a", "a"])


@pytest.mark.parametrize("mode", b.VARIANTS)
def test_loss_and_directional_derivatives(mode):
    x, target = inputs()
    p = b.initialize(71)
    flat, restore = ravel_pytree(p)
    assert flat.size == b.PARAMETERS == 1178 and flat.dtype == jnp.float64
    f = lambda w: b.objective(restore(w), x, target, mode)[0]  # noqa: E731
    loss, grad = jax.value_and_grad(f)(flat)
    assert jnp.isfinite(loss) and jnp.isfinite(grad).all()
    rng = np.random.default_rng(412)
    for _ in range(3):
        v = rng.normal(size=flat.shape)
        v /= np.linalg.norm(v)
        h = 2e-5
        fd = (f(flat + h * v) - f(flat - h * v)) / (2 * h)
        np.testing.assert_allclose(grad @ v, fd, atol=1e-9, rtol=1e-7)
    terms = b.objective(p, x, target, mode)[1]
    expected = terms[0] if mode == "direct" else terms[:3].sum()
    np.testing.assert_allclose(loss, expected)
    if mode == "direct":
        assert np.all(np.array(restore(grad)[1][0][:, 0]) == 0)


def test_all_at_floor_finite_and_disabled_features_hidden():
    x, t = inputs()
    p = b.initialize(43)
    for mode in b.VARIANTS:
        loss, parts = b.objective(p, x, jnp.zeros_like(t), mode)
        assert parts[2] == 0 and np.isfinite(loss)
        assert np.all(b.evaluate(p, x, mode)[0] >= 0)
    for mode, n in (("weather", 13), ("canopy", 21)):
        alt = x.at[:, n:].add(200)
        np.testing.assert_array_equal(b.evaluate(p, x, mode)[0], b.evaluate(p, alt, mode)[0])


def test_sample_matches_live_features_and_guards_teacher_path():
    rng = np.random.default_rng(10)
    n = 366
    shape = (n, 48)
    sw = rng.uniform(-1, 1, size=shape)
    sw[365, 0] = 1.0
    sw[364, 47] = -1.0
    next_light = cache.light_after(sw)
    assert not next_light[-1, -1] and next_light[364, -1]
    np.testing.assert_array_equal(next_light.ravel()[:-1], sw.ravel()[1:] > 1e-8)
    weather = rng.normal(size=(*shape, 13))
    canopy = rng.normal(size=(n, 8))
    qair = np.full(shape, 0.018)
    h = rng.random(shape)
    end = net.Fields(
        rng.random(shape), qair + 0.002, rng.random(shape), rng.normal(size=(*shape, 11)), rng.random((*shape, 11))
    )
    t = end._replace(qsurf=qair + 0.004, humrel=1 - end.humrel)
    sample = SimpleNamespace(plant=canopy + 1, target=t, weather=weather, qair=qair)
    slots = b.slots(["a"])["a"][:n]
    norm = net.Norm(net.Scale(0.5, 0.1), net.Scale(0.001, 0.001), net.Scale(0.3, 0.5))
    result = cache.make_inputs(sample, end, h, 1 - h, canopy, norm, slots, sw)
    whole = b.predictors(weather, canopy, h, end, norm)
    np.testing.assert_array_equal(result["x"], whole[np.arange(n)[:, None], slots])
    np.testing.assert_allclose(result["target"], 4.0)
    np.testing.assert_allclose(result["old"], 2.0)
    assert not np.allclose(result["physical"], result["x"])
    p = b.initialize(71)
    emitted = b.emit(p, weather, canopy, h, end, norm, qair)
    alt = end._replace(qsurf=np.full(shape, np.nan))
    np.testing.assert_array_equal(emitted.qsurf, b.emit(p, weather, canopy, h, alt, norm, qair).qsurf)
    assert np.all(emitted.qsurf >= qair)
    np.testing.assert_array_equal(emitted.humrel, end.humrel)
    for k in (0, 364, 365):
        day = jax.tree.map(lambda a: a[k], end)
        np.testing.assert_allclose(
            b.emit(p, weather[k], canopy[k], h[k], day, norm, qair[k]).qsurf, emitted.qsurf[k], rtol=0, atol=1e-12
        )


def test_step_ends_cross_day_and_use_terminal_values():
    inlet = np.arange(96).reshape(2, 48)
    y = cache.as_ends(
        {"humrel": inlet, "qsurf": -inlet, "growth": None, "stempdiag": None, "shumdiag": None},
        {"column.humrel": 96, "column.qsurf": -96},
    )
    np.testing.assert_array_equal(y.humrel.ravel(), np.arange(1, 97))
    np.testing.assert_array_equal(y.qsurf.ravel(), -np.arange(1, 97))
