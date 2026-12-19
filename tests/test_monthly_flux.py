"""Local regression checks for learned flux feedback, zero control, and timing."""

import json
from types import SimpleNamespace as NS

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from research.monthly_coarse_graining import daily_boundary as net
from research.monthly_coarse_graining import daily_fit, flux_fit, flux_measure
from research.monthly_coarse_graining import flux_boundary as fb
from research.monthly_coarse_graining.fit_water import scripts


def sample():
    def scale(n):
        return net.Scale(jnp.zeros(n), jnp.ones(n))

    norm = net.Norm(scale(13), net.Scale(0.0, 1e-3), scale(11))
    p = fb.extend(net.initialize(seed=11, width=5, memory=7), 11)
    weather = jnp.reshape(jnp.linspace(-0.5, 0.5, 48 * 13), (48, 13))
    air = NS(temp_air=jnp.full(48, 298.0), qair=jnp.full(48, 0.01))
    day = fb.Atmosphere(air, net.encode(p, norm, weather), weather, False, 48)
    return p, norm, day


def test_zero_control_preserves_every_original_head():
    p, norm, day = sample()
    m, plant, water = jnp.zeros(7), jnp.linspace(0.5, 1.0, 8), jnp.array([1.0, -0.2, -0.3, 2.0])
    previous = net.decode(p, norm, m, plant, day.code, day.air.qair)
    now, y = fb.decode(p, norm, m, plant, water, day)
    jax.tree.map(np.testing.assert_array_equal, previous, (now, y.prediction))
    assert y.temperature.shape == y.limit.shape == (48,)
    assert (y.temperature > 273.15).all() and (y.limit > 0).all() and (y.limit < 1).all()

    def value(ctx, vol):
        return fb.decode(dict(p, water_context=ctx), norm, m, plant, vol, day)[0].sum()

    zero = p["water_context"]
    dctx, dvol = jax.grad(value, (0, 1))(zero, water)
    assert np.all(np.isfinite(dctx)) and np.all(np.linalg.norm(dctx, axis=1) > 0)
    np.testing.assert_array_equal(dvol, jnp.zeros(4))
    changed = zero.at[0].set(1.0)
    assert value(changed, water) != value(changed, -water)


def test_water_loss_respects_half_hours_and_end_store():
    xr = jnp.linspace(-0.15, 0.1, 96).reshape(2, 48)
    temp = 298.0 + xr
    z = flux_fit.WaterTarget(temp, xr, xr, xr, xr[:, -1])
    f = NS(transpir=xr, wet=xr, bare=xr, store=xr.at[:, 0].set(10.0))

    def terms(f):
        return flux_fit.losses(NS(temperature=temp), f, z)

    np.testing.assert_array_equal(terms(f), np.zeros(6))
    f.wet = f.wet.at[1, 0].add(0.125).at[1, 47].add(-0.125)
    np.testing.assert_array_equal(terms(f) > 1e-16, [0, 0, 1, 0, 0, 0])
    f.wet = -xr
    np.testing.assert_array_equal(terms(f) > 1e-16, [0, 0, 1, 0, 1, 0])


def test_frozen_weights_validate_control_and_hash(tmp_path):
    p, norm, _ = sample()
    ck = tmp_path / "weights.npz"
    manifest = dict(
        network=dict(seed=11, width=5, memory=7),
        completed=1,
        source=scripts(flux_fit.SOURCES),
        experiment=dict(feedback=False),
        checkpoints={"1": dict(sha=daily_fit.save(ck, p, norm), file=ck.name)},
    )

    def load():
        (tmp_path / "run.json").write_text(json.dumps(manifest), encoding="utf-8")
        return fb.load_fit(tmp_path)

    stored = load()
    jax.tree.map(np.testing.assert_array_equal, stored[:2], (p, norm))
    p["water_context"] = jnp.ones_like(p["water_context"])
    ck = tmp_path / "changed.npz"
    manifest["checkpoints"]["1"] = dict(sha=daily_fit.save(ck, p, norm), file=ck.name)
    with pytest.raises(ValueError, match="control connection"):
        load()
    manifest["experiment"]["feedback"] = True
    assert np.all(load()[0]["water_context"] == 1.0)
    manifest["source"]["flux_day"] = "0" * 64
    with pytest.raises(ValueError, match="flux model"):
        load()


def test_gradient_diagnostic_separates_entries_and_norm_overflow():
    norms, counts = flux_measure.gradient_report(
        dict(stable=(np.array([3.0e200]), np.array([4.0e200])), zero=np.zeros(3), bad=np.array([np.nan, np.inf]))
    )
    assert counts == dict(stable=0, zero=0, bad=2)
    assert norms["stable"] == pytest.approx(5.0e200) and norms["zero"] == 0.0 and norms["bad"] is None
    json.dumps((norms, counts), allow_nan=False)
