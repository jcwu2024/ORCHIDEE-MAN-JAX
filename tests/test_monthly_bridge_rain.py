"""The extra rain inputs must be causal, differentiable and removable."""

from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from research.monthly_coarse_graining import bridge_rain as model
from research.monthly_coarse_graining import daily_boundary as net
from research.monthly_coarse_graining import rooted_boundary, rooted_model


def test_registered_count_and_unit_rain_response():
    p = model.initialize(rooted_boundary.initialize(43), 43)
    assert sum(a.size for a in jax.tree.leaves(p)) == model.COUNT == 37704
    x = jnp.zeros(72)
    v = jnp.zeros(11)
    r = jnp.zeros(12)
    for mode in model.MODES:
        f = model.flags(mode)
        h = p["rain"]
        d = model.injection(p, jnp.ones(12), jnp.asarray(8.0), f)
        jax.tree.map(np.testing.assert_array_equal, d, p["m48"])
        keep = model.retention(h, f, x, v)
        np.testing.assert_allclose(keep, np.exp(-1 / model.TAU), rtol=1e-14)
        new = model.carry(h, f, r, 1.0, x, v)
        np.testing.assert_array_equal(new, 0.0 if mode == "today" else 1.0)
        later = model.carry(h, f, new, 0.0, x, v)
        np.testing.assert_allclose(later, 0 if mode == "today" else keep)
    with pytest.raises(ValueError):
        model.flags("future")
    with pytest.raises(ValueError):
        model.retention(h, f, x[:4], v)


def test_physical_sensitivity_and_fixed_meteorology():
    p = model.initialize(rooted_boundary.initialize(71), 71)
    h = p["rain"]
    sig = jnp.sin(jnp.arange(72))

    def count(a, f):
        # Rain is identical in every parameter scenario. Only the living term changes.
        return jnp.sum(model.carry(h, f, jnp.ones(12), 3.0, sig, jnp.ones(11) * a))

    eps = 1e-5
    for mode in model.MODES:
        flags = model.flags(mode)
        d = jax.grad(count)(1.0, flags)
        fd = (count(1 + eps, flags) - count(1 - eps, flags)) / (2 * eps)
        np.testing.assert_allclose(d, fd, rtol=1e-6, atol=1e-9)
        assert bool(d != 0.0) == (mode == "living")


@pytest.mark.parametrize("signed", [False, True])
def test_advance_sees_current_rain_prior_memory_and_one_exchange_only(monkeypatch, signed):
    p = model.initialize(rooted_boundary.initialize(43), 43)
    p["rain"]["inject"] = jnp.eye(13, 168, k=144)
    site = SimpleNamespace(arjv=2.0, salt=0.8)
    plant = SimpleNamespace(lai=4.0, veget=0.8, vcmax=50.0, temp_growth=27.0)
    old = rooted_model.State(plant, jnp.r_[jnp.zeros(48), jnp.ones(12)], 0.2, 0.013, 0.8, 35040, None)
    day = SimpleNamespace(
        air=SimpleNamespace(precip_rain=jnp.full(48, 0.125)),
        code=net.Code(jnp.zeros((48, 24)), jnp.ones(72)),
        new_year=jnp.asarray(True),
        end_clock=jnp.asarray(35088),
    )
    pred = SimpleNamespace(end=SimpleNamespace(humrel=jnp.linspace(0.2, 0.8, 48)))
    x = SimpleNamespace(gpp=jnp.ones(48), gsmean=jnp.ones(48))
    calls = []

    def step(s, state, params, d, core, norm, *, trace):
        assert trace and state.memory.shape == (48,)
        calls.append(core["decoder"][1] - p["m48"]["decoder"][1])
        return state._replace(clock=d.end_clock), (SimpleNamespace(inundation=0.3), pred, x)

    monkeypatch.setattr(model.signed_rooted if signed else model.rooted_model, "advance", step)
    results = []
    for name in ("weather", "living", "living"):
        new, daily = model.advance(site, old, None, day, p, None, model.flags(name), signed=signed)
        assert new.memory.shape == (60,) and daily.inundation == 0.3
        np.testing.assert_allclose(calls[-1][:13], np.arcsinh(np.r_[6.0, 1.0 / model.TAU]), rtol=1e-13, atol=1e-14)
        assert (new.memory[48:] >= 6.0).all() and (new.memory[48:] <= 7.0).all()
        results.append(new.memory)
        x.gpp = x.gpp * 10.0
    assert len(calls) == 3
    np.testing.assert_array_equal(calls[0], calls[-1])
    assert not np.array_equal(results[0], results[1])
    assert not np.array_equal(results[1], results[2])
